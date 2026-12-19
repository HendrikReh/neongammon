# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Batch position evaluation for the Neongammon bot engine.

Evaluates lists of positions in parallel, returning cubeless probabilities,
cubeless equity, cubeful equity, and (for pre-roll) cube decisions.

Parallelization happens in C++ across positions.  Individual multi-ply
evaluations run serially so there is no double-parallelization.

Typical usage::

    from neongammon.batch import batch_evaluate, batch_post_move_evaluate

    # Pre-roll positions (with cube decisions)
    positions = [
        {"board": STARTING_BOARD, "cube_value": 1, "cube_owner": "centered"},
        {"board": other_board,    "cube_value": 2, "cube_owner": "player"},
    ]
    results = batch_evaluate(positions, eval_level="3ply")
    for r in results:
        print(f"Eq: {r.cubeless_equity:+.3f}  CF: {r.cubeful_equity:+.3f}")

    # Post-move positions (after a player moves, before opponent rolls)
    post_positions = [
        {"board": post_move_board1, "cube_owner": "centered"},
        {"board": post_move_board2, "cube_owner": "player"},
    ]
    results = batch_post_move_evaluate(post_positions, eval_level="1ply")
    for r in results:
        print(f"CL={r.cubeless_equity:+.3f}  CF={r.cubeful_equity:+.3f}")

Each call loads the model's weights (~15 ms for Stage 11, twice for N-ply
checker play before the base was shared). Callers that submit many small
batches load them once instead by passing a :class:`BatchModels`::

    models = BatchModels()            # production model; loads lazily
    for chunk in chunks:
        batch_checker_play(chunk, eval_level="2ply", models=models)
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

from ._native import load_native
from ._primitives import (
    _validate_analysis_board,
    _validate_away_scores,
    _validate_bool_flag,
    _validate_crawford_context,
    _validate_dice,
)
from .cubeful import CUBEFUL_FILTERED_PLIES
from .direct_cubeful import (
    IntuitiveCubefulAnalytics,
    _ArrayLazyIntuitiveCubefulAnalytics,
    _eval_ply_to_label,
    _flip_owner_str,
    _gammonless_mode,
    resolve_direct_weights,
)
from .facade import BgBotAnalyzer, _optimal_action
from .runtime import _notify_thread_budget
from .strategies import (
    _extension_constant, contact_cube_life, contact_cube_slope,
    _normalize_cube_context, _resolved_thread_budget, _validate_cube_limit,
    _validate_thread_count, load_bearoff_db, resolve_owner,
)

bgbot_cpp = load_native()
from .types import CheckerPlayResult, CubeActionResult, CubeDecisionResult, MoveAnalysis, PostMoveAnalysis, Probabilities
from .weights import WeightConfig, bearoff_db_path, default_weights

_LEVELS = ("1ply", "2ply", "3ply", "4ply")
_PLY_LABEL_TABLE: tuple[str, ...] = ("Rollout", "1-ply", "2-ply", "3-ply", "4-ply")

_DIRECT_ENGINE_CACHE: dict[tuple[str, ...], Any] = {}
_DIRECT_ENGINE_LOCK = threading.Lock()


def _get_cached_direct_engine(weights: WeightConfig) -> Any:
    key = resolve_direct_weights(weights=weights)
    with _DIRECT_ENGINE_LOCK:
        eng = _DIRECT_ENGINE_CACHE.get(key)
        if eng is None:
            eng = bgbot_cpp.DirectCubefulEngine(*key)
            eng.set_bifurcation_policy(1, 0.005)
            _DIRECT_ENGINE_CACHE[key] = eng
        return eng

#: Cube life of the pre-roll and post-move batch paths: at every depth they
#: apply Janowski once, at the root, to cubeless probs (N-ply probs from
#: 2-ply on), with no cube tree. That is the construct the analyzer's 1-ply
#: money value was fitted for; the N-ply values were fitted for the cube
#: tree's 1-ply leaves instead. Measured 2026-11-19 against XG on the money
#: benchmark's 2,196 cube positions (scripts/score_batch_cube_life_xg.py),
#: batch_cube_action cube PR with the engine's 0.68 / the 1-ply value / the
#: 2-ply value: 2-ply 2.33 / 1.00 / 1.20, 3-ply 1.97 / 1.04 / 1.15, 4-ply
#: 1.98 / 0.94 / 0.95. Money only, like the analyzer's (the native side
#: applies contact_x to money positions alone).
ROOT_JANOWSKI_CUBE_LIFE_PLY = 1


#: Auto mode (``n_threads=0``) of the 1-ply pre-roll and post-move batches
#: starts one worker per this many positions. Each position costs about 5 us
#: there, less than starting and joining a worker, so the native default (one
#: worker per core) made small batches slower. Measured 2026-11-19 (Stage 11,
#: M4 Pro, warm BatchModels), median us: 4 positions 21 serial / 56 auto,
#: 8: 37 / 78, 32: 142 serial / 96 at 4 workers / 153 auto, 128: 755 / 290 at
#: 8 workers; with 8 per worker every size is within 7% of its best count.
#: Checker play (~100 us per 1-ply position) and N-ply evaluations keep the
#: native default, which already caps workers at the batch size.
CHEAP_POSITIONS_PER_WORKER = 8


def _auto_threads(n_threads: int, n_positions: int, n_plies: int) -> int:
    """The thread count for a pre-roll / post-move batch: an explicit count
    as given; in auto mode at 1-ply, one worker per
    ``CHEAP_POSITIONS_PER_WORKER`` positions, at most one per core."""
    n_threads = _validate_thread_count(n_threads, "n_threads")
    if n_threads > 0 or n_plies > 1:
        return n_threads
    return max(1, min(os.cpu_count() or 1, n_positions // CHEAP_POSITIONS_PER_WORKER))


def _root_cube_life_kwargs() -> dict:
    return dict(contact_x=contact_cube_life(ROOT_JANOWSKI_CUBE_LIFE_PLY),
                contact_x_pip_slope=contact_cube_slope(ROOT_JANOWSKI_CUBE_LIFE_PLY))


def _group_by_rule_key(
    items: list,
    keys: list[tuple[bool, ...] | None],
    fallback_key: tuple[bool, ...],
) -> list[tuple[tuple[bool, ...], list[int], list]]:
    """Group batch items by effective money-play rule flags.

    Match rows pass ``None`` as their key because C++ ignores Jacoby/beaver on
    match positions; merging them into the first money group keeps mixed
    money+match batches in a single native call whenever all money rows share
    the same flags.
    """
    default_key = next((k for k in keys if k is not None), fallback_key)
    grouped: dict[tuple[bool, ...], tuple[list[int], list]] = {}
    for idx, (item, raw_key) in enumerate(zip(items, keys)):
        key = default_key if raw_key is None else raw_key
        bucket = grouped.get(key)
        if bucket is None:
            grouped[key] = ([idx], [item])
        else:
            bucket[0].append(idx)
            bucket[1].append(item)
    return [(k, idxs, sub) for k, (idxs, sub) in grouped.items()]


def _check_level(eval_level: str) -> int:
    """The depth of a batch evaluation level; raises ValueError for any other."""
    if eval_level not in _LEVELS:
        raise ValueError(
            f"Unsupported eval_level for batch: {eval_level!r}. "
            f"Use '1ply', '2ply', '3ply', or '4ply'."
        )
    return int(eval_level[0])


class BatchModels:
    """Loaded strategies for the batch functions, owned by the caller.

    Every batch function builds the strategies it needs from ``weights``
    unless it is given a ``BatchModels``; then it takes them from here, and
    they stay loaded for the next call. The base (1-ply) strategy is loaded
    once, on first use, and every N-ply strategy is built around it, so no
    weights are loaded twice. Results are the same either way.

    ``bearoff_db`` works as in :class:`~neongammon.BgBotAnalyzer`: True (the
    default) loads the one-sided bearoff database from ``data/``, a string
    loads it from that path, False leaves it out. With it, the 1-ply strategy
    returns the database's exact probs at bearoff positions and the N-ply
    strategies stop their search there, as the analyzer's do; a missing
    file leaves it out silently, as the analyzer does.

    Strategies are immutable once built and safe to share between threads
    and between concurrent batch calls; their N-ply caches are per thread.
    """

    def __init__(self, weights: WeightConfig | None = None,
                 bearoff_db: bool | str | os.PathLike[str] = True):
        self.weights = default_weights() if weights is None else weights
        if isinstance(bearoff_db, bool):
            self._db_path = bearoff_db_path() if bearoff_db else None
        elif isinstance(bearoff_db, (str, os.PathLike)):
            self._db_path = os.fspath(bearoff_db)
        else:
            raise TypeError(
                f"bearoff_db must be a bool, str, or os.PathLike, got {type(bearoff_db).__name__}"
            )
        self._lock = threading.Lock()
        self._raw_base = None
        self._base = None
        self._multipy: dict[tuple, object] = {}
        self._direct_engine = None

    @classmethod
    def from_analyzer(cls, analyzer: BgBotAnalyzer) -> BatchModels:
        """Share the analyzer's model weights and bearoff database."""
        return analyzer._models

    @property
    def bearoff_db(self):
        """The bearoff database, loaded on first use (shared per process), or
        None when off or missing."""
        return load_bearoff_db(self._db_path) if self._db_path else None

    def direct_engine(self):
        """The Stage 13 :class:`DirectCubefulEngine`, loaded lazily and cached."""
        if self.weights.strategy_type != "direct_cubeful":
            raise ValueError(
                f"direct_engine() requires a direct_cubeful model, got {self.weights.strategy_type!r}"
            )
        with self._lock:
            if self._direct_engine is None:
                self._direct_engine = _get_cached_direct_engine(self.weights)
            return self._direct_engine

    def base(self):
        """The 1-ply strategy, loaded on first use (bearoff-aware when the
        database is loaded)."""
        with self._lock:
            if self._base is None:
                w = self.weights
                args = (w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
                if w.routing is not None:
                    routing = _extension_constant("RoutingManifest")()
                    for name, value in w.routing.items():
                        setattr(routing, name, value)
                    self._raw_base = bgbot_cpp.create_strategy(*args, routing=routing)
                else:
                    self._raw_base = bgbot_cpp.create_strategy(*args)
                self._base = (self._raw_base if self.bearoff_db is None else
                              bgbot_cpp.BearoffStrategy(self._raw_base, self.bearoff_db))
            return self._base

    def multipy(self, n_plies: int, filter_max_moves: int = 5,
                filter_threshold: float = 0.08):
        """The N-ply strategy for these settings, built around :meth:`base`.

        The cached strategy uses serial evaluation. The batch scheduler owns
        parallelism across rows and within cube-aware candidate searches.
        """
        key = (n_plies, filter_max_moves, float(filter_threshold))
        self.base()
        with self._lock:
            strategy = self._multipy.get(key)
            if strategy is None:
                # Around the raw base, with the database attached to the
                # search itself, as BgBotAnalyzer builds its N-ply strategy.
                strategy = bgbot_cpp.create_multipy_from_base(
                    self._raw_base, n_plies=n_plies,
                    filter_max_moves=filter_max_moves,
                    filter_threshold=filter_threshold,
                    parallel_evaluate=False, parallel_threads=0)
                if self.bearoff_db is not None:
                    bgbot_cpp.multipy_set_bearoff_db(strategy, self.bearoff_db)
                self._multipy[key] = strategy
            return strategy


def _resolve_models(weights, models, bearoff_db) -> BatchModels:
    if models is None:
        return BatchModels(weights, bearoff_db=True if bearoff_db is None else bearoff_db)
    if weights is not None and weights is not models.weights:
        raise ValueError("pass weights or models, not both")
    if bearoff_db is not None:
        raise ValueError("pass bearoff_db to BatchModels, not with models=")
    return models


@dataclass
class PositionEval:
    """Result of evaluating a single pre-roll position."""

    probs: Probabilities | None
    cubeless_equity: float | None
    cubeful_equity: float
    equity_nd: float
    equity_dt: float
    equity_dp: float
    should_double: bool
    should_take: bool
    optimal_action: str
    is_beaver: bool = False
    equity_dt_unbeavered: float | None = None
    outcomes_nd: Any | None = None
    outcomes_dt: Any | None = None
    outcomes_optimal: Any | None = None


def batch_evaluate(
    positions: list[dict],
    eval_level: str = "1ply",
    weights: WeightConfig | None = None,
    *,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    models: BatchModels | None = None,
    bearoff_db: bool | str | None = None,
) -> list[PositionEval]:
    """Evaluate a batch of pre-roll positions in parallel.

    Each position dict must contain:
        board: list[int]  — 26-element board from mover's perspective
        cube_value: int   — current cube value (1, 2, 4, ...)
        cube_owner: str   — "centered", "player", or "opponent"

    Optional match play and cube cap fields:
        away1: int           — points player needs (0 = money game)
        away2: int           — points opponent needs (0 = money game)
        is_crawford: bool    — True if Crawford game
        max_cube_value: int  — maximum cube (0 = unlimited, or power of two >= 2)

    Args:
        positions: List of position dicts.
        eval_level: ``"1ply"``, ``"2ply"``, ``"3ply"``, or ``"4ply"``.
        weights: Weight configuration (defaults to production model).
        n_threads: Number of threads for position-level parallelism
            (0 = auto-detect all cores).
        filter_max_moves: Max moves for N-ply move filter.
        filter_threshold: Equity threshold for N-ply move filter.
        jacoby: If True, gammons/backgammons don't count when cube is
            centered (money games only). Ignored for match play positions.
        beaver: If True, opponent can beaver after being doubled
            (money games only). Ignored for match play positions.
        models: Loaded strategies to use and keep (see :class:`BatchModels`);
            give this or ``weights``.
        bearoff_db: The bearoff database, as in :class:`BatchModels` (default
            on, like the analyzer); give it with ``weights``, not ``models``.

    Returns:
        List of :class:`PositionEval`, one per input position.
    """
    n_plies = _check_level(eval_level)
    n_threads = _validate_thread_count(n_threads, "n_threads")
    jacoby = _validate_bool_flag(jacoby, "jacoby")
    beaver = _validate_bool_flag(beaver, "beaver")
    models = _resolve_models(weights, models, bearoff_db)
    if models.weights.strategy_type != "direct_cubeful" and (
        gammonless or any(p.get("gammonless") for p in positions)
    ):
        raise ValueError("gammonless requires Stage 13 unlimited play")
    if not positions:
        return []

    if models.weights.strategy_type == "direct_cubeful":
        eng = models.direct_engine()
        direct_reqs = []
        for p in positions:
            board = _validate_analysis_board(p["board"])
            cube_value = p.get("cube_value", 1)
            cube_owner = resolve_owner(p.get("cube_owner", "centered"))
            away1 = p.get("away1", 0)
            away2 = p.get("away2", 0)
            is_crawford = p.get("is_crawford", False)
            max_cube_value = p.get("max_cube_value", 0)
            _validate_away_scores(away1, away2)
            _validate_cube_limit(cube_value, max_cube_value)
            _validate_crawford_context(away1, away2, cube_value, cube_owner, is_crawford)
            row_jacoby = _validate_bool_flag(p.get("jacoby", jacoby), "jacoby")
            row_beaver = _validate_bool_flag(p.get("beaver", beaver), "beaver")
            row_gml = _gammonless_mode(p.get("gammonless", gammonless))
            if row_gml and (away1 > 0 or away2 > 0):
                raise ValueError("gammonless requires unlimited play")
            direct_reqs.append({
                "board": board,
                "cube_value": cube_value,
                "cube_owner": cube_owner,
                "away1": away1,
                "away2": away2,
                "is_crawford": is_crawford,
                "max_cube_value": max_cube_value,
                "jacoby": False if row_gml else row_jacoby,
                "beaver": row_beaver,
                "gammonless": row_gml,
            })
        threads = _auto_threads(n_threads, len(direct_reqs), n_plies)
        _notify_thread_budget(
            "batch_evaluate",
            _resolved_thread_budget(threads),
            plies=n_plies, cubeful=True,
        )
        raw_cds = eng.batch_cube_action(
            direct_reqs,
            n_plies=n_plies,
            n_threads=threads,
            jacoby=jacoby,
            beaver=beaver,
            max_cube_value=0,
        )
        return [
            PositionEval(
                probs=(Probabilities.from_list(list(cd.probs)) if getattr(cd, "has_cubeless", False) else None),
                cubeless_equity=(float(cd.cubeless_equity) if getattr(cd, "has_cubeless", False) else None),
                cubeful_equity=float(cd.equity_nd),
                equity_nd=float(cd.equity_nd),
                equity_dt=float(cd.equity_dt),
                equity_dp=float(cd.equity_dp),
                should_double=bool(cd.should_double),
                should_take=bool(cd.should_take),
                optimal_action=_optimal_action(
                    bool(cd.should_double), bool(cd.should_take), bool(cd.is_beaver)
                ),
                is_beaver=bool(cd.is_beaver),
                equity_dt_unbeavered=(None if bool(cd.is_beaver) else float(cd.equity_dt)),
                outcomes_nd=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_nd),
                outcomes_dt=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_dt),
                outcomes_optimal=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_optimal),
            )
            for cd in raw_cds
        ]

    # Build (board, cube_value, CubeOwner[, away1, away2, is_crawford[, max_cube_value]]) tuples for C++
    cpp_positions = []
    rule_keys: list[tuple[bool, bool] | None] = []
    for p in positions:
        board = _validate_analysis_board(p["board"])
        cube_value = p.get("cube_value", 1)
        cube_owner = resolve_owner(p.get("cube_owner", "centered"))
        away1 = p.get("away1", 0)
        away2 = p.get("away2", 0)
        is_crawford = p.get("is_crawford", False)
        max_cube_value = p.get("max_cube_value", 0)
        _validate_away_scores(away1, away2)
        _validate_cube_limit(cube_value, max_cube_value)
        _validate_crawford_context(away1, away2, cube_value, cube_owner, is_crawford)
        row_jacoby = _validate_bool_flag(p.get("jacoby", jacoby), "jacoby")
        row_beaver = _validate_bool_flag(p.get("beaver", beaver), "beaver")
        if away1 == 0 and away2 == 0:
            rule_keys.append((row_jacoby, row_beaver))
        else:
            rule_keys.append(None)
        if max_cube_value:
            cpp_positions.append((board, cube_value, cube_owner,
                                  away1, away2, is_crawford, max_cube_value))
        elif away1 != 0 or away2 != 0:
            cpp_positions.append((board, cube_value, cube_owner,
                                  away1, away2, is_crawford))
        else:
            cpp_positions.append((board, cube_value, cube_owner))

    # Jacoby and beaver apply to the money positions only: the native side
    # checks each position's match state (CubeInfo::jacoby_active needs
    # is_money(), and the beaver lives on the money paths), so match rows in
    # the same batch ignore the flags and money rows keep their per-row flags.

    strategy = (models.base() if n_plies == 1 else
                models.multipy(n_plies, filter_max_moves, filter_threshold))
    threads = _auto_threads(n_threads, len(cpp_positions), n_plies)
    _notify_thread_budget(
        "batch_evaluate",
        _resolved_thread_budget(threads),
        plies=n_plies, cubeful=True,
    )
    groups = _group_by_rule_key(cpp_positions, rule_keys, (False, False))
    if len(groups) == 1:
        (grp_jacoby, grp_beaver), _, grp_pos = groups[0]
        raw_results = bgbot_cpp.batch_evaluate_positions(
            grp_pos, strategy, threads,
            jacoby=grp_jacoby, beaver=grp_beaver, **_root_cube_life_kwargs(),
        )
    else:
        raw_results = [None] * len(cpp_positions)
        for (grp_jacoby, grp_beaver), idxs, grp_pos in groups:
            grp_threads = _auto_threads(n_threads, len(grp_pos), n_plies)
            sub_results = bgbot_cpp.batch_evaluate_positions(
                grp_pos, strategy, grp_threads,
                jacoby=grp_jacoby, beaver=grp_beaver, **_root_cube_life_kwargs(),
            )
            for idx, r in zip(idxs, sub_results):
                raw_results[idx] = r

    return [
        PositionEval(
            probs=Probabilities.from_list(list(r["probs"])),
            cubeless_equity=r["cubeless_equity"],
            cubeful_equity=r["cubeful_equity"],
            equity_nd=r["equity_nd"],
            equity_dt=r["equity_dt"],
            equity_dp=r["equity_dp"],
            should_double=bool(r["should_double"]),
            should_take=bool(r["should_take"]),
            optimal_action=r["optimal_action"],
            is_beaver=bool(r.get("is_beaver", False)),
            equity_dt_unbeavered=r.get("equity_dt_unbeavered", r["equity_dt"]),
        )
        for r in raw_results
    ]


def batch_post_move_evaluate(
    positions: list[dict],
    eval_level: str = "1ply",
    weights: WeightConfig | None = None,
    *,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    models: BatchModels | None = None,
    bearoff_db: bool | str | None = None,
) -> list[PostMoveAnalysis]:
    """Evaluate a batch of post-move positions in parallel.

    "Post-move" means the board is from the perspective of the player who
    just moved, right before the opponent rolls.  The NN is evaluated
    directly (no flip/invert), producing post-move probabilities.

    Each position dict must contain:
        board: list[int]   — 26-element post-move board (mover's perspective)
        cube_owner: str    — "centered", "player", or "opponent"

    Optional fields:
        cube_value: int      — current cube value (default 1)
        away1: int           — points player needs (0 = money game)
        away2: int           — points opponent needs (0 = money game)
        is_crawford: bool    — True if Crawford game
        max_cube_value: int  — maximum cube (0 = unlimited, or power of two >= 2)

    Args:
        positions: List of position dicts.
        eval_level: ``"1ply"``, ``"2ply"``, ``"3ply"``, or ``"4ply"``.
        weights: Weight configuration (defaults to production model).
        n_threads: Number of threads for position-level parallelism
            (0 = auto-detect all cores).
        filter_max_moves: Max moves for N-ply move filter.
        filter_threshold: Equity threshold for N-ply move filter.
        jacoby: If True, gammons/backgammons don't count when cube is
            centered (money games only). Ignored for match play positions.
        models: Loaded strategies to use and keep (see :class:`BatchModels`);
            give this or ``weights``.
        bearoff_db: The bearoff database, as in :class:`BatchModels` (default
            on, like the analyzer); give it with ``weights``, not ``models``.

    Returns:
        List of :class:`~neongammon.types.PostMoveAnalysis`, one per input position.
    """
    n_plies = _check_level(eval_level)
    n_threads = _validate_thread_count(n_threads, "n_threads")
    jacoby = _validate_bool_flag(jacoby, "jacoby")
    beaver = _validate_bool_flag(beaver, "beaver")
    models = _resolve_models(weights, models, bearoff_db)
    if models.weights.strategy_type != "direct_cubeful" and (
        gammonless or any(p.get("gammonless") for p in positions)
    ):
        raise ValueError("gammonless requires Stage 13 unlimited play")
    if not positions:
        return []

    if models.weights.strategy_type == "direct_cubeful":
        level_label = f"{n_plies}-ply"
        eng = models.direct_engine()
        direct_reqs = []
        for p in positions:
            board = _validate_analysis_board(p["board"])
            ow_raw = p.get("cube_owner", "centered")
            cube_owner = resolve_owner(ow_raw)
            away1 = p.get("away1", 0)
            away2 = p.get("away2", 0)
            is_crawford = p.get("is_crawford", False)
            cube_value = p.get("cube_value", 1)
            max_cube_value = p.get("max_cube_value", 0)
            _validate_away_scores(away1, away2)
            _validate_cube_limit(cube_value, max_cube_value)
            _validate_crawford_context(away1, away2, cube_value, cube_owner, is_crawford)
            row_jacoby = _validate_bool_flag(p.get("jacoby", jacoby), "jacoby")
            row_beaver = _validate_bool_flag(p.get("beaver", beaver), "beaver")
            row_gml = _gammonless_mode(p.get("gammonless", gammonless))
            if row_gml and (away1 > 0 or away2 > 0):
                raise ValueError("gammonless requires unlimited play")
            direct_reqs.append({
                "board": list(bgbot_cpp.flip_board(board)),
                "cube_value": cube_value,
                "cube_owner": _flip_owner_str(ow_raw),
                "away1": away2,
                "away2": away1,
                "is_crawford": is_crawford,
                "max_cube_value": max_cube_value,
                "jacoby": False if row_gml else row_jacoby,
                "beaver": row_beaver,
                "gammonless": row_gml,
            })
        threads = _auto_threads(n_threads, len(direct_reqs), n_plies)
        _notify_thread_budget(
            "batch_post_move_evaluate",
            _resolved_thread_budget(threads),
            plies=n_plies, cubeful=True,
        )
        raw_cds = eng.batch_cube_action(
            direct_reqs,
            n_plies=n_plies,
            n_threads=threads,
            jacoby=jacoby,
            beaver=beaver,
            max_cube_value=0,
        )
        out_pm: list[PostMoveAnalysis] = []
        for cd in raw_cds:
            pm_p: Probabilities | None = None
            pm_cl: float | None = None
            if getattr(cd, "has_cubeless", False):
                cp = list(cd.probs)
                pm_p = Probabilities.from_list([1.0 - cp[0], cp[3], cp[4], cp[1], cp[2]])
                pm_cl = -float(cd.cubeless_equity)
            out_pm.append(
                PostMoveAnalysis(
                    probs=pm_p,
                    cubeless_equity=pm_cl,
                    cubeful_equity=-float(cd.optimal_equity),
                    eval_level=level_label,
                    outcomes=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_optimal).flip_perspective(),
                )
            )
        return out_pm

    # Build (board, CubeOwner, cube_value[, away1, away2, is_crawford[, max_cube_value]]) tuples
    cpp_positions = []
    rule_keys: list[tuple[bool] | None] = []
    for p in positions:
        board = _validate_analysis_board(p["board"])
        cube_owner = resolve_owner(p.get("cube_owner", "centered"))
        away1 = p.get("away1", 0)
        away2 = p.get("away2", 0)
        is_crawford = p.get("is_crawford", False)
        cube_value = p.get("cube_value", 1)
        max_cube_value = p.get("max_cube_value", 0)
        _validate_away_scores(away1, away2)
        _validate_cube_limit(cube_value, max_cube_value)
        _validate_crawford_context(away1, away2, cube_value, cube_owner, is_crawford)
        row_jacoby = _validate_bool_flag(p.get("jacoby", jacoby), "jacoby")
        if away1 == 0 and away2 == 0:
            rule_keys.append((row_jacoby,))
        else:
            rule_keys.append(None)
        if max_cube_value:
            cpp_positions.append((board, cube_owner, cube_value,
                                  away1, away2, is_crawford, max_cube_value))
        elif away1 != 0 or away2 != 0:
            cpp_positions.append((board, cube_owner, cube_value,
                                  away1, away2, is_crawford))
        else:
            cpp_positions.append((board, cube_owner, cube_value))

    # Jacoby applies to the money positions only; the native side checks
    # each position's match state, so a match row never switches it off for
    # the money rows of the same batch.

    strategy = (models.base() if n_plies == 1 else
                models.multipy(n_plies, filter_max_moves, filter_threshold))
    threads = _auto_threads(n_threads, len(cpp_positions), n_plies)
    _notify_thread_budget(
        "batch_post_move_evaluate",
        _resolved_thread_budget(threads),
        plies=n_plies, cubeful=True,
    )
    groups = _group_by_rule_key(cpp_positions, rule_keys, (False,))
    if len(groups) == 1:
        (grp_jacoby,), _, grp_pos = groups[0]
        raw_results = bgbot_cpp.batch_evaluate_post_move(
            grp_pos, strategy, threads,
            jacoby=grp_jacoby, **_root_cube_life_kwargs(),
        )
    else:
        raw_results = [None] * len(cpp_positions)
        for (grp_jacoby,), idxs, grp_pos in groups:
            grp_threads = _auto_threads(n_threads, len(grp_pos), n_plies)
            sub_results = bgbot_cpp.batch_evaluate_post_move(
                grp_pos, strategy, grp_threads,
                jacoby=grp_jacoby, **_root_cube_life_kwargs(),
            )
            for idx, r in zip(idxs, sub_results):
                raw_results[idx] = r
    level_label = f"{n_plies}-ply"

    return [
        PostMoveAnalysis(
            probs=Probabilities.from_list(list(r["probs"])),
            cubeless_equity=r["cubeless_equity"],
            cubeful_equity=r["cubeful_equity"],
            eval_level=level_label,
        )
        for r in raw_results
    ]


def batch_cube_action(
    positions: list[dict],
    eval_level: str = "1ply",
    weights: WeightConfig | None = None,
    *,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    models: BatchModels | None = None,
    bearoff_db: bool | str | None = None,
) -> list[CubeActionResult]:
    """Evaluate cube decisions for a batch of pre-roll positions in parallel.

    This is a convenience wrapper around :func:`batch_evaluate` that returns
    :class:`~neongammon.types.CubeActionResult` objects (the same type returned by
    ``BgBotAnalyzer.cube_action()``).

    Cube decisions use Janowski interpolation on the N-ply cubeless probs
    (same approach as ``batch_evaluate``), **not** the expensive recursive
    N-ply cubeful search from ``cube_decision_nply``.  This is much faster
    and adequate for most use cases.  In money positions the conversion uses
    the analyzer's 1-ply contact cube life at every depth
    (``ROOT_JANOWSKI_CUBE_LIFE_PLY``): Janowski at the root is the construct
    that value was fitted for.

    Each position dict must contain:
        board: list[int]  — 26-element board from mover's perspective
        cube_value: int   — current cube value (1, 2, 4, ...)
        cube_owner: str   — "centered", "player", or "opponent"

    Optional match play and cube cap fields:
        away1: int           — points player needs (0 = money game)
        away2: int           — points opponent needs (0 = money game)
        is_crawford: bool    — True if Crawford game
        max_cube_value: int  — maximum cube (0 = unlimited, or power of two >= 2)

    Args:
        positions: List of position dicts.
        eval_level: ``"1ply"``, ``"2ply"``, ``"3ply"``, or ``"4ply"``.
        weights: Weight configuration (defaults to production model).
        n_threads: Number of threads for position-level parallelism
            (0 = auto-detect all cores).
        filter_max_moves: Max moves for N-ply move filter.
        filter_threshold: Equity threshold for N-ply move filter.
        models: Loaded strategies to use and keep (see :class:`BatchModels`);
            give this or ``weights``.
        bearoff_db: The bearoff database, as in :class:`BatchModels` (default
            on, like the analyzer); give it with ``weights``, not ``models``.

    Returns:
        List of :class:`~neongammon.types.CubeActionResult`, one per input position.
    """
    evals = batch_evaluate(
        positions,
        eval_level=eval_level,
        weights=weights,
        n_threads=n_threads,
        filter_max_moves=filter_max_moves,
        filter_threshold=filter_threshold,
        jacoby=jacoby,
        gammonless=gammonless,
        beaver=beaver,
        models=models,
        bearoff_db=bearoff_db,
    )

    level_label = f"{_check_level(eval_level)}-ply"

    return [
        CubeActionResult(
            probs=e.probs,
            cubeless_equity=e.cubeless_equity,
            equity_nd=e.equity_nd,
            equity_dt=e.equity_dt,
            equity_dp=e.equity_dp,
            should_double=e.should_double,
            should_take=e.should_take,
            optimal_equity=(
                e.equity_nd if not e.should_double
                else e.equity_dt if e.should_take
                else e.equity_dp
            ),
            optimal_action=e.optimal_action,
            eval_level=level_label,
            is_beaver=e.is_beaver,
            equity_dt_unbeavered=(
                None if e.is_beaver and e.equity_dt_unbeavered is None
                else (e.equity_dt_unbeavered if e.equity_dt_unbeavered is not None else e.equity_dt)
            ),
            outcomes_nd=e.outcomes_nd,
            outcomes_dt=e.outcomes_dt,
            outcomes_optimal=e.outcomes_optimal,
        )
        for e in evals
    ]


def batch_cube_action_nply(
    positions: list[dict],
    eval_level: str = "2ply",
    weights: WeightConfig | None = None,
    *,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    decision_only: bool = False,
    models: BatchModels | None = None,
    bearoff_db: bool | str | None = None,
) -> list[CubeActionResult | CubeDecisionResult]:
    """Run the analyzer's recursive cube search in parallel across positions.

    Each entry accepts the board and cube context of BgBotAnalyzer.cube_action,
    including max_cube_value and optional jacoby/beaver overrides. The optional
    contact_x and contact_x_pip_slope fields override the money contact defaults.
    With decision_only=True the cubeless search is skipped. Neither search uses
    a root checker filter. At 3- and 4-ply, changing filter_max_moves (5) or
    filter_threshold (0.08) raises ValueError in either mode. At 1- and
    2-ply these settings are accepted and ignored.
    """
    ply = _check_level(eval_level)
    n_threads = _validate_thread_count(n_threads, "n_threads")
    jacoby = _validate_bool_flag(jacoby, "jacoby")
    beaver = _validate_bool_flag(beaver, "beaver")
    models = _resolve_models(weights, models, bearoff_db)
    if models.weights.strategy_type != "direct_cubeful":
        if gammonless or any(p.get("gammonless") for p in positions):
            raise ValueError("gammonless requires Stage 13 unlimited play")
        bgbot_cpp._validate_batch_move_filter(ply, filter_max_moves, filter_threshold, False)
    if not positions:
        return []
    if models.weights.strategy_type == "direct_cubeful":
        eng = models.direct_engine()
        direct_reqs = []
        for p in positions:
            board = _validate_analysis_board(p["board"])
            value, cap = p.get("cube_value", 1), p.get("max_cube_value", 0)
            a1, a2 = p.get("away1", 0), p.get("away2", 0)
            row_jacoby, row_beaver = _normalize_cube_context(
                value, a1, a2, p.get("jacoby", jacoby), p.get("beaver", beaver), cap,
                cube_owner=p.get("cube_owner", "centered"),
                is_crawford=p.get("is_crawford", False),
            )
            row_gml = _gammonless_mode(p.get("gammonless", gammonless))
            if row_gml and (a1 > 0 or a2 > 0):
                raise ValueError("gammonless requires unlimited play")
            direct_reqs.append({
                "board": board,
                "cube_value": value,
                "cube_owner": resolve_owner(p.get("cube_owner", "centered")),
                "away1": a1,
                "away2": a2,
                "is_crawford": p.get("is_crawford", False),
                "max_cube_value": cap,
                "jacoby": False if row_gml else row_jacoby,
                "beaver": row_beaver,
                "gammonless": row_gml,
            })
        _notify_thread_budget(
            "batch_cube_action_nply",
            _resolved_thread_budget(n_threads),
            plies=ply, cubeful=True,
        )
        raw_cds = eng.batch_cube_action(
            direct_reqs,
            n_plies=ply,
            n_threads=n_threads,
            jacoby=jacoby,
            beaver=beaver,
            max_cube_value=0,
            with_outcomes=not decision_only,
        )
        level_label = f"{ply}-ply"
        results = []
        for cd in raw_cds:
            action = _optimal_action(bool(cd.should_double), bool(cd.should_take), bool(cd.is_beaver))
            if decision_only:
                results.append(CubeDecisionResult(
                    equity_nd=float(cd.equity_nd),
                    equity_dt=float(cd.equity_dt),
                    equity_dp=float(cd.equity_dp),
                    should_double=bool(cd.should_double),
                    should_take=bool(cd.should_take),
                    optimal_equity=float(cd.optimal_equity),
                    optimal_action=action,
                    eval_level=level_label,
                    is_beaver=bool(cd.is_beaver),
                    equity_dt_unbeavered=(None if bool(cd.is_beaver) else float(cd.equity_dt)),
                ))
            else:
                results.append(CubeActionResult(
                    probs=(Probabilities.from_list(list(cd.probs)) if getattr(cd, "has_cubeless", False) else None),
                    cubeless_equity=(float(cd.cubeless_equity) if getattr(cd, "has_cubeless", False) else None),
                    equity_nd=float(cd.equity_nd),
                    equity_dt=float(cd.equity_dt),
                    equity_dp=float(cd.equity_dp),
                    should_double=bool(cd.should_double),
                    should_take=bool(cd.should_take),
                    optimal_equity=float(cd.optimal_equity),
                    optimal_action=action,
                    eval_level=level_label,
                    is_beaver=bool(cd.is_beaver),
                    equity_dt_unbeavered=(None if bool(cd.is_beaver) else float(cd.equity_dt)),
                    outcomes_nd=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_nd),
                    outcomes_dt=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_dt),
                    outcomes_optimal=IntuitiveCubefulAnalytics.from_cpp(cd.outcomes_optimal),
                ))
        return results
    inputs = []
    for p in positions:
        board = _validate_analysis_board(p["board"])
        value, cap = p.get("cube_value", 1), p.get("max_cube_value", 0)
        a1, a2 = p.get("away1", 0), p.get("away2", 0)
        row_jacoby, row_beaver = _normalize_cube_context(
            value, a1, a2, p.get("jacoby", jacoby), p.get("beaver", beaver), cap,
            cube_owner=p.get("cube_owner", "centered"),
            is_crawford=p.get("is_crawford", False),
        )
        money = a1 == a2 == 0
        info = bgbot_cpp.CubeInfo(
            value, resolve_owner(p.get("cube_owner", "centered")), a1, a2,
            p.get("is_crawford", False), row_jacoby,
            row_beaver, cap,
            p.get("contact_x", contact_cube_life(ply, a1, a2)) if money else -1.0,
            p.get("contact_x_pip_slope", contact_cube_slope(ply, a1, a2)) if money else 0.0,
        )
        inputs.append((board, info))
    _notify_thread_budget(
        "batch_cube_action_nply",
        _resolved_thread_budget(n_threads),
        plies=ply, cubeful=True,
    )
    raw = bgbot_cpp.batch_cube_action_nply(
        inputs, models.base(), models.bearoff_db, ply, n_threads, decision_only,
        filter_max_moves, filter_threshold,
    )
    results = []
    for r in raw:
        r["eval_level"] = f"{ply}-ply"
        r["optimal_action"] = _optimal_action(r["should_double"], r["should_take"], r["is_beaver"])
        if decision_only:
            results.append(CubeDecisionResult(**r))
        else:
            r["probs"] = Probabilities.from_list(r["probs"])
            results.append(CubeActionResult(**r))
    return results


def batch_checker_play(
    positions: list[dict],
    eval_level: str = "1ply",
    weights: WeightConfig | None = None,
    *,
    n_threads: int = 0,
    filter_max_moves: int = 5,
    filter_threshold: float = 0.08,
    jacoby: bool = True,
    gammonless: bool | str = False,
    beaver: bool = True,
    models: BatchModels | None = None,
    bearoff_db: bool | str | None = None,
) -> list[CheckerPlayResult]:
    """Evaluate checker play for a batch of positions in parallel.

    For each input position (board + dice + cube), generates all legal moves,
    scores them, applies filtering, and optionally re-scores survivors at
    N-ply.  Returns the full ranked move list for each position.

    Each position dict must contain:
        board: list[int]    — 26-element pre-move board (mover's perspective)
        die1: int           — first die value (1-6)
        die2: int           — second die value (1-6)
        cube_value: int     — current cube value (1, 2, 4, ...)
        cube_owner: str     — "centered", "player", or "opponent"

    Optional per-position fields:
        away1: int               — points player needs (0 = money game)
        away2: int               — points opponent needs (0 = money game)
        is_crawford: bool        — True if Crawford game
        max_cube_value: int      — maximum cube (0 = unlimited, or power of two >= 2)
        force_boards: list[list[int]] — post-move boards to always score at N-ply

    Args:
        positions: List of position dicts.
        eval_level: ``"1ply"``, ``"2ply"``, ``"3ply"``, or ``"4ply"``.
        weights: Weight configuration (defaults to production model).
        n_threads: Thread budget shared across positions and candidate searches
            (0 = auto-detect all cores).
        filter_max_moves: Cap on initial 2-ply root candidates (default 5).
        filter_threshold: 1-ply cubeful equity window for the same candidates
            (default 0.08). Forced moves and promotions can add candidates.
            At 3- and 4-ply every root move is searched. Changing either
            filter setting at those depths raises ValueError. At 1-ply
            the settings are accepted and ignored.
        jacoby: If True, gammons/backgammons don't count when cube is
            centered (money games only). Ignored for match play positions.
        beaver: If True, opponent can beaver after being doubled
            (money games only). Ignored for match play positions.
        models: Loaded strategies to use and keep (see :class:`BatchModels`);
            give this or ``weights``. The N-ply search is built around the
            same base as the 1-ply scoring, so one set of weights is loaded.
        bearoff_db: The bearoff database, as in :class:`BatchModels` (default
            on, like the analyzer); give it with ``weights``, not ``models``.

    Returns:
        List of :class:`~neongammon.types.CheckerPlayResult`, one per input
        position.  Each contains a ``moves`` list sorted best-first by
        cubeful equity: the list ``BgBotAnalyzer.checker_play`` gives at the
        same level and bearoff database setting.  At the depths in
        ``CUBEFUL_FILTERED_PLIES`` (2-ply) the 1-ply filter's survivors and
        promotions are evaluated at the requested ply and the rest at 1-ply;
        at 3-ply and deeper every move is.
    """
    n_plies = _check_level(eval_level)
    n_threads = _validate_thread_count(n_threads, "n_threads")
    jacoby = _validate_bool_flag(jacoby, "jacoby")
    beaver = _validate_bool_flag(beaver, "beaver")
    models = _resolve_models(weights, models, bearoff_db)
    if models.weights.strategy_type != "direct_cubeful":
        if gammonless or any(p.get("gammonless") for p in positions):
            raise ValueError("gammonless requires Stage 13 unlimited play")
        bgbot_cpp._validate_batch_move_filter(n_plies, filter_max_moves, filter_threshold,
                                             n_plies in CUBEFUL_FILTERED_PLIES)
    if not positions:
        return []

    if models.weights.strategy_type == "direct_cubeful":
        level_label = f"{n_plies}-ply"
        eng = models.direct_engine()
        direct_reqs = []
        for p in positions:
            board = _validate_analysis_board(p["board"])
            die1, die2 = _validate_dice(p["die1"], p["die2"])
            cube_value = p.get("cube_value", 1)
            cube_owner = resolve_owner(p.get("cube_owner", "centered"))
            max_cube_value = p.get("max_cube_value", 0)
            away1 = p.get("away1", 0)
            away2 = p.get("away2", 0)
            is_crawford = p.get("is_crawford", False)
            _validate_away_scores(away1, away2)
            _validate_cube_limit(cube_value, max_cube_value)
            _validate_crawford_context(away1, away2, cube_value, cube_owner, is_crawford)
            row_jacoby = _validate_bool_flag(p.get("jacoby", jacoby), "jacoby")
            row_beaver = _validate_bool_flag(p.get("beaver", beaver), "beaver")
            row_gml = _gammonless_mode(p.get("gammonless", gammonless))
            if row_gml and (away1 > 0 or away2 > 0):
                raise ValueError("gammonless requires unlimited play")
            direct_reqs.append({
                "board": board,
                "die1": die1,
                "die2": die2,
                "cube_value": cube_value,
                "cube_owner": cube_owner,
                "away1": away1,
                "away2": away2,
                "is_crawford": is_crawford,
                "max_cube_value": max_cube_value,
                "jacoby": False if row_gml else row_jacoby,
                "beaver": row_beaver,
                "gammonless": row_gml,
            })
        _notify_thread_budget(
            "batch_checker_play",
            _resolved_thread_budget(n_threads),
            plies=n_plies, cubeful=True,
        )
        (
            offs_arr,
            boards_arr,
            eq_arr,
            diff_arr,
            ply_arr,
            has_cl,
            cl_eq_arr,
            probs_arr,
            p78_arr,
            sc_arr,
            so_arr,
        ) = eng.batch_checker_play_arrays(
            direct_reqs,
            n_plies=n_plies,
            n_threads=n_threads,
            jacoby=jacoby,
            beaver=beaver,
            max_cube_value=0,
            filter_max_moves=filter_max_moves,
            filter_threshold=filter_threshold,
        )
        offs_list = offs_arr.tolist()
        boards_list = boards_arr.tolist()
        eq_list = eq_arr.tolist()
        diff_list = diff_arr.tolist()
        ply_list = ply_arr.tolist()
        sc_list = sc_arr.tolist()
        so_list = so_arr.tolist()
        ply_tbl = _PLY_LABEL_TABLE
        new_prob = object.__new__
        if has_cl:
            cl_list = cl_eq_arr.tolist()
            pr_list = probs_arr.tolist()
            all_moves = []
            for k in range(len(eq_list)):
                pr_k = pr_list[k]
                p_obj = new_prob(Probabilities)
                p_obj.win, p_obj.gammon_win, p_obj.backgammon_win, p_obj.gammon_loss, p_obj.backgammon_loss = pr_k
                pl_code = ply_list[k]
                lbl = ply_tbl[pl_code] if 0 <= pl_code < 5 else _eval_ply_to_label(pl_code)
                all_moves.append(
                    MoveAnalysis(
                        board=boards_list[k],
                        equity=eq_list[k],
                        cubeless_equity=cl_list[k],
                        probs=p_obj,
                        equity_diff=diff_list[k],
                        eval_level=lbl,
                        outcomes=_ArrayLazyIntuitiveCubefulAnalytics(p78_arr, k, sc_list[k], so_list[k]),
                    )
                )
        else:
            all_moves = [
                MoveAnalysis(
                    board=boards_list[k],
                    equity=eq_list[k],
                    cubeless_equity=None,
                    probs=None,
                    equity_diff=diff_list[k],
                    eval_level=(ply_tbl[ply_list[k]] if 0 <= ply_list[k] < 5 else _eval_ply_to_label(ply_list[k])),
                    outcomes=_ArrayLazyIntuitiveCubefulAnalytics(p78_arr, k, sc_list[k], so_list[k]),
                )
                for k in range(len(eq_list))
            ]

        results = []
        for i, req in enumerate(direct_reqs):
            s0 = offs_list[i]
            s1 = offs_list[i + 1]
            mvs_i = all_moves[s0:s1]
            results.append(
                CheckerPlayResult(
                    moves=mvs_i,
                    board=req["board"],
                    die1=req["die1"],
                    die2=req["die2"],
                    eval_level=mvs_i[0].eval_level if mvs_i else level_label,
                )
            )
        return results

    # Build input dicts with CubeOwner enum for C++
    cpp_inputs = []
    rule_keys: list[tuple[bool, bool] | None] = []
    for p in positions:
        board = _validate_analysis_board(p["board"])
        die1, die2 = _validate_dice(p["die1"], p["die2"])
        cube_value = p.get("cube_value", 1)
        max_cube_value = p.get("max_cube_value", 0)
        _validate_cube_limit(cube_value, max_cube_value)
        d = {
            "board": board,
            "die1": die1,
            "die2": die2,
            "cube_value": cube_value,
            "cube_owner": resolve_owner(p.get("cube_owner", "centered")),
        }
        away1 = p.get("away1", 0)
        away2 = p.get("away2", 0)
        is_crawford = p.get("is_crawford", False)
        _validate_away_scores(away1, away2)
        _validate_crawford_context(away1, away2, cube_value, d["cube_owner"], is_crawford)
        row_jacoby = _validate_bool_flag(p.get("jacoby", jacoby), "jacoby")
        row_beaver = _validate_bool_flag(p.get("beaver", beaver), "beaver")
        if away1 == 0 and away2 == 0:
            rule_keys.append((row_jacoby, row_beaver))
        else:
            rule_keys.append(None)
        if away1 != 0 or away2 != 0:
            d["away1"] = away1
            d["away2"] = away2
            d["is_crawford"] = is_crawford
        if max_cube_value:
            d["max_cube_value"] = max_cube_value
        force_boards = p.get("force_boards")
        if force_boards:
            d["force_boards"] = [list(b) for b in force_boards]
        cpp_inputs.append(d)

    strategy_1ply = models.base()
    strategy_nply = (
        None if n_plies == 1 else models.multipy(n_plies, filter_max_moves, filter_threshold)
    )

    # Jacoby and beaver apply to the money positions only; the native side
    # checks each position's match state, so a match row never switches them
    # off for the money rows of the same batch.

    _notify_thread_budget(
        "batch_checker_play",
        _resolved_thread_budget(n_threads),
        plies=n_plies, cubeful=True,
    )

    def _run_checker_group(grp_inputs: list[dict], grp_jacoby: bool, grp_beaver: bool):
        if n_plies == 1:
            return bgbot_cpp.batch_checker_play(
                grp_inputs, strategy_1ply,
                filter_max_moves, filter_threshold, n_threads,
                jacoby=grp_jacoby,
                beaver=grp_beaver,
                contact_x_1ply=contact_cube_life(1),
                contact_x_pip_slope_1ply=contact_cube_slope(1),
            )
        return bgbot_cpp.batch_checker_play(
            grp_inputs, strategy_1ply,
            strategy_nply,
            filter_max_moves, filter_threshold, n_threads,
            jacoby=grp_jacoby,
            beaver=grp_beaver,
            contact_x_1ply=contact_cube_life(1),
            contact_x_pip_slope_1ply=contact_cube_slope(1),
            contact_x_nply=contact_cube_life(n_plies),
            contact_x_pip_slope_nply=contact_cube_slope(n_plies),
            cubeful_filtered_plies=sorted(CUBEFUL_FILTERED_PLIES),
        )

    groups = _group_by_rule_key(cpp_inputs, rule_keys, (False, False))
    if len(groups) == 1:
        (grp_jacoby, grp_beaver), _, grp_inputs = groups[0]
        raw_results = _run_checker_group(grp_inputs, grp_jacoby, grp_beaver)
    else:
        raw_results = [None] * len(cpp_inputs)
        for (grp_jacoby, grp_beaver), idxs, grp_inputs in groups:
            sub_results = _run_checker_group(grp_inputs, grp_jacoby, grp_beaver)
            for idx, r in zip(idxs, sub_results):
                raw_results[idx] = r
    level_label = f"{n_plies}-ply"

    results = []
    for i, raw in enumerate(raw_results):
        inp = cpp_inputs[i]
        moves = [
            MoveAnalysis(
                board=[int(v) for v in m["board"]],
                equity=m["equity"],
                cubeless_equity=m["cubeless_equity"],
                probs=Probabilities.from_list(list(m["probs"])),
                equity_diff=m["equity_diff"],
                eval_level=m["eval_level"],
            )
            for m in raw["moves"]
        ]
        results.append(CheckerPlayResult(
            moves=moves,
            board=list(inp["board"]),
            die1=inp["die1"],
            die2=inp["die2"],
            eval_level=level_label,
        ))
    return results
