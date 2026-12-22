# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""High-level analysis interface for the Neongammon bot engine.

This module provides :class:`BgBotAnalyzer`, the main entry point for
checker play and cube action analysis at any evaluation level (1-ply
through N-ply and Monte Carlo rollout).

Typical usage::

    from neongammon import BgBotAnalyzer

    analyzer = BgBotAnalyzer()                       # 1-ply, cubeful
    result = analyzer.checker_play(STARTING_BOARD, 3, 1)
    for m in result.moves:
        print(f"{m.equity:+.3f}  {m.probs.win:.1%}")
"""

from __future__ import annotations

from dataclasses import replace
import struct as _struct
from typing import TYPE_CHECKING, Any

from ._native import load_native
from ._primitives import _normalize_cube_context, _validate_analysis_board, _validate_dice
from .cubeful import _CubefulAnalyzer
from .direct_cubeful import (
    DirectCubefulAnalyzer,
    _ArrayLazyIntuitiveCubefulAnalytics,
    _eval_ply_to_label,
    _gammonless_mode,
)
from .luck import roll_luck as _roll_luck
from .rollout import RolloutCancelled, _RolloutAnalyzer
from .runtime import _notify_thread_budget

bgbot_cpp = load_native()
from .strategies import (
    _CubelessBase,
    _MultiPlyAnalyzer,
    _OnePlyAnalyzer,
    _cube_limit_kwargs,
    _janowski_1ply_equity,
    _resolved_thread_budget,
    _validate_thread_count,
    contact_cube_life,
    contact_cube_slope,
    flip_owner,
    load_bearoff_db,
    resolve_owner,
)
from .types import (
    CheckerPlayResult,
    CubeActionResult,
    CubeDecisionResult,
    LuckResult,
    MoveAnalysis,
    PostMoveAnalysis,
    Probabilities,
)
from .weights import WeightConfig

if TYPE_CHECKING:
    from .batch import BatchModels


def _normalize_analyzer_cube_context(
    cube_value: int, away1: int, away2: int, jacoby: bool, beaver: bool, max_cube_value: int,
    cube_owner: object = "centered",
    is_crawford: bool = False,
) -> tuple[bool, bool]:
    resolve_owner(cube_owner)
    bgbot_cpp._validate_met_away_scores(away1, away2)
    return _normalize_cube_context(
        cube_value, away1, away2, jacoby, beaver, max_cube_value,
        cube_owner=cube_owner, is_crawford=is_crawford,
    )


def _classify_move_game_plans(board: list[int]) -> tuple[str, str]:
    gp = bgbot_cpp.classify_game_plan(board)
    player_gp = gp.name.lower() if hasattr(gp, "name") else str(gp).lower()
    flipped = bgbot_cpp.flip_board(board)
    gp2 = bgbot_cpp.classify_game_plan(flipped)
    opponent_gp = gp2.name.lower() if hasattr(gp2, "name") else str(gp2).lower()
    return player_gp, opponent_gp


def _dict_to_move_analysis(d: dict, include_game_plans: bool = False) -> MoveAnalysis:
    """Convert an internal result dict to a :class:`MoveAnalysis`."""
    player_gp = None
    opponent_gp = None
    if include_game_plans:
        player_gp, opponent_gp = _classify_move_game_plans(d["board"])

    return MoveAnalysis(
        board=d["board"],
        equity=d["equity"],
        cubeless_equity=d.get("cubeless_equity", d["equity"]),
        probs=Probabilities.from_list(d["probs"]),
        equity_diff=d.get("equity_diff", 0.0),
        eval_level=d["eval_level"],
        player_game_plan=player_gp,
        opponent_game_plan=opponent_gp,
        std_error=d.get("std_error"),
        prob_std_errors=d.get("prob_std_errors"),
    )


def _optimal_action(should_double: bool, should_take: bool,
                    is_beaver: bool = False) -> str:
    if not should_double:
        return "No Double"
    if is_beaver:
        return "Double/Beaver"
    if should_take:
        return "Double/Take"
    return "Double/Pass"


def _resolve_cube_vig(weights: WeightConfig, cube_vig: str | None) -> str:
    if weights.strategy_type == "direct_cubeful":
        if cube_vig is None or cube_vig == "direct":
            return "direct"
        raise ValueError(
            f"cube_vig={cube_vig!r} is incompatible with direct_cubeful models (only None or 'direct')"
        )
    if cube_vig is None or cube_vig == "janowski":
        return "janowski"
    raise ValueError(
        f"cube_vig={cube_vig!r} is unsupported for {weights.strategy_type!r} (only None or 'janowski')"
    )


def _direct_progress(progress_callback):
    """Adapt a ``callback(completed, total, partial)`` to the Stage 13 engine's
    ``(completed, total)``. Partial move results are not available there."""
    if progress_callback is None or progress_callback is False:
        return None
    return lambda completed, total: progress_callback(completed, total, [])


def _direct_rollout_plies(
    eval_level, decision_ply, late_ply, truncation_ply,
    checker, checker_late, cube, cube_late,
) -> dict:
    """Map a full rollout's per-purpose ``TrialEvalConfig``s onto the Stage 13
    engine's in-trial depths, by the rollout engine's own rules:

    * checker play: ``checker`` (else ``decision_ply``) before ``late_threshold``,
      then ``checker_late``, else ``checker``, else ``late_ply``, else ``decision_ply``;
    * cube decisions: ``cube`` (else ``decision_ply``), then ``cube_late``, else
      ``cube``, else the same late fallback;
    * truncation: ``truncation_ply``, else ``decision_ply``.
    """
    if str(eval_level).strip().lower() not in ("rollout", "r"):
        return dict(decision_ply=decision_ply, late_ply=late_ply, truncation_ply=truncation_ply)

    def ply_of(cfg, name):
        if cfg is None or not cfg.is_set():
            return 0
        if cfg.is_rollout():
            raise ValueError(
                f"Stage 13 rollouts cannot use a truncated rollout as the in-trial {name} "
                "evaluation; choose an N-ply depth (1-4) instead"
            )
        return int(cfg.ply)

    c = ply_of(checker, "checker")
    c_late = ply_of(checker_late, "late checker")
    q = ply_of(cube, "cube")
    q_late = ply_of(cube_late, "late cube")
    late_base = late_ply if late_ply >= 1 else decision_ply
    return dict(
        decision_ply=c or decision_ply,
        late_ply=c_late or c or late_base,
        truncation_ply=truncation_ply if truncation_ply > 0 else decision_ply,
        cube_ply=q or decision_ply,
        cube_late_ply=q_late or q or late_base,
    )


def _make_fast_cube_cls(eng: Any):
    class _FastCubeActionResult(CubeActionResult):
        def __init__(
            self,
            cubeless_equity,
            equity_nd,
            equity_dt,
            equity_dp,
            should_double,
            should_take,
            optimal_equity,
            optimal_action,
            eval_level,
            is_beaver,
            pack_bytes,
        ):
            self.cubeless_equity = cubeless_equity
            self.equity_nd = equity_nd
            self.equity_dt = equity_dt
            self.equity_dp = equity_dp
            self.should_double = should_double
            self.should_take = should_take
            self.optimal_equity = optimal_equity
            self.optimal_action = optimal_action
            self.eval_level = eval_level
            self.is_beaver = is_beaver
            self.equity_dt_unbeavered = None if is_beaver else equity_dt
            self.cubeless_se = None
            self.equity_nd_se = None
            self.equity_dt_se = None
            self.equity_dt_unbeavered_se = None
            self.equity_double_gap_se = None
            self.details = None
            self._pack = pack_bytes
            self._probs_c = False
            self._outs_c = None

        @property
        def probs(self) -> Probabilities | None:
            v = self._probs_c
            if v is not False:
                return v
            if self.cubeless_equity is None:
                self._probs_c = None
                return None
            p = Probabilities(*_struct.unpack_from("<5f", self._pack, 4))
            self._probs_c = p
            return p

        @probs.setter
        def probs(self, val: Probabilities | None) -> None:
            self._probs_c = val

        def _ensure_outs(self):
            outs = self._outs_c
            if outs is not None:
                return outs
            pb = self._pack
            if pb[0] == 1:
                p78, sc0, so0, sc1, so1, sc2, so2 = eng.materialize_v6_cube_outcomes(pb)
            else:
                p78 = pb[24 : 24 + 936]
                sc0, so0, sc1, so1, sc2, so2 = _struct.unpack_from("<6i", pb, 24 + 936)
            outs = (
                _ArrayLazyIntuitiveCubefulAnalytics(p78, 0, sc0, so0),
                _ArrayLazyIntuitiveCubefulAnalytics(p78, 1, sc1, so1),
                _ArrayLazyIntuitiveCubefulAnalytics(p78, 2, sc2, so2),
            )
            self._outs_c = outs
            return outs

        @property
        def outcomes_nd(self):
            return self._ensure_outs()[0]

        @outcomes_nd.setter
        def outcomes_nd(self, val) -> None:
            o = self._ensure_outs()
            self._outs_c = (val, o[1], o[2])

        @property
        def outcomes_dt(self):
            return self._ensure_outs()[1]

        @outcomes_dt.setter
        def outcomes_dt(self, val) -> None:
            o = self._ensure_outs()
            self._outs_c = (o[0], val, o[2])

        @property
        def outcomes_optimal(self):
            return self._ensure_outs()[2]

        @outcomes_optimal.setter
        def outcomes_optimal(self, val) -> None:
            o = self._ensure_outs()
            self._outs_c = (o[0], o[1], val)

    return _FastCubeActionResult


def _make_fast_move_cls(eng: Any):
    class _FastMoveAnalysis(MoveAnalysis):
        def __init__(self, board, equity, cubeless_equity, equity_diff, eval_level, pack_bytes, idx):
            self.board = board
            self.equity = equity
            self.cubeless_equity = cubeless_equity
            self.equity_diff = equity_diff
            self.eval_level = eval_level
            self.player_game_plan = None
            self.opponent_game_plan = None
            self.std_error = None
            self.prob_std_errors = None
            self._pack = pack_bytes
            self._idx = idx
            self._probs_c = False
            self._out_c = None

        @property
        def probs(self) -> Probabilities | None:
            v = self._probs_c
            if v is not False:
                return v
            if self.cubeless_equity is None:
                self._probs_c = None
                return None
            p = Probabilities(*eng.unpack_v6_move_probs5(self._pack, self._idx))
            self._probs_c = p
            return p

        @probs.setter
        def probs(self, val: Probabilities | None) -> None:
            self._probs_c = val

        @property
        def outcomes(self):
            o = self._out_c
            if o is not None:
                return o
            pb = self._pack
            idx = self._idx
            if pb[0] == 1:
                p78, sc, so = eng.materialize_v6_move_outcome(pb, idx)
                o = _ArrayLazyIntuitiveCubefulAnalytics(p78, 0, sc, so)
            else:
                (nm,) = _struct.unpack_from("<I", pb, 4)
                p78_end = 8 + nm * 312
                prb_end = p78_end + nm * 20
                sc, so = _struct.unpack_from("<2i", pb, prb_end + idx * 8)
                o = _ArrayLazyIntuitiveCubefulAnalytics(memoryview(pb)[8:p78_end], idx, sc, so)
            self._out_c = o
            return o

        @outcomes.setter
        def outcomes(self, val) -> None:
            self._out_c = val

    return _FastMoveAnalysis


class _UnsetType:
    def __repr__(self) -> str:
        return "<default>"


_UNSET: Any = _UnsetType()
_FIXED_DEPTH_LEVELS: frozenset[str] = frozenset(("1ply", "2ply", "3ply", "4ply"))
_TRUNCATED_PRESET_LEVELS: frozenset[str] = frozenset(("truncated1", "truncated2", "truncated3"))
#: Half-moves after which a Stage 13 rollout trial ends (``trunc_depth`` in direct_cubeful.h).
_DIRECT_MAX_TRIAL_STEPS = 200


class BgBotAnalyzer:
    """High-level interface to the Neongammon bot engine.

    Thread-safe: multiple threads can call analysis methods concurrently.
    For rollout evaluation levels, concurrent rollout calls on the same
    instance serialize internally while ``cancel()``, ``reset_cancel()``, and
    ``set_seed()`` affect the shared instance.

    Args:
        weights: Weight file configuration (defaults to production model).
        eval_level: ``'1ply'``, ``'2ply'``, ``'3ply'``, ``'4ply'``,
            ``'truncated1'``, ``'truncated2'``, ``'truncated3'``, or ``'rollout'``.
        cubeful: If True, compute cubeful equities via Janowski.
        filter_max_moves: Candidate-selection filter width for
            ``eval_level='rollout'`` checker play — how many of the top
            scored moves are rolled out (default 5; the rest keep their
            filter-stage equity). Ignored by other eval levels.
        filter_threshold: Equity window for the same filter — candidates
            more than this far below the best are dropped even within the
            ``filter_max_moves`` cap (default 0.08).
        parallel_threads: Thread count (0 = auto-detect).
        n_trials: Rollout trial count.
        truncation_depth: Rollout truncation (0 = play to completion).
        decision_ply: Ply depth for move selection during rollout trials.
        truncation_ply: Ply depth for evaluation at the truncation point
            (-1 = same as ``decision_ply``). Only used by ``eval_level='rollout'``;
            the named ``truncated1/2/3`` levels fix their own truncation ply.
        late_ply: Ply for move selection after ``late_threshold`` half-moves
            (-1 = same as ``decision_ply``).
        late_threshold: Half-move index where decision ply switches to ``late_ply``.
        seed: RNG seed for rollout.
        checker: TrialEvalConfig for checker play during rollout trials.
        checker_late: TrialEvalConfig for late-game checker play.
        cube: TrialEvalConfig for cube decisions during rollout trials.
        ultra_late_threshold: Half-move where trial checker play drops to 1-ply
            (default 9999: never). Stage 13 has no such drop and raises
            ``ValueError`` below 200, the longest trial it plays; use
            ``late_ply`` and ``late_threshold`` there.
        cubeful_trial_moves: Pick trial moves by cubeful equity (default True).
            Stage 13 always does and raises ``ValueError`` for False.
        cubeful_late_threshold: Half-move where trial moves switch to cubeless
            selection (default 0: follow ``ultra_late_threshold``). Stage 13
            raises ``ValueError`` unless it is 0 or at least 200.
        prefilter_threshold: Two-stage checker_play filter for rollout levels.
            When > 0, stage 1 culls candidates with > prefilter_threshold
            1-ply equity error from best (no count cap), then stage 2 applies
            the TINY filter at 2-ply on the survivors before rollout. Defaults
            to 0.15 for truncated2, truncated3, and any non-truncated rollout
            (eval_level="rollout" with truncation_depth=0); 0.0 (legacy
            single-stage 1-ply TINY) for truncated1 and user-configured
            truncated rollouts. Pass an explicit value to override.
            Stage 11R only: Stage 13 screens candidates with its own fixed
            2-ply filter and raises ``ValueError`` for an explicit value.
        target_se: Adaptive stopping for ``eval_level='rollout'``. When > 0,
            batches of ``n_trials`` are added until the standard error reaches
            this value (default 0.0: one batch). On Stage 13 both the reported
            no-double and double/take errors must reach it.
        max_batches: Most batches to run when ``target_se`` > 0 (default 50).
    """

    def __init__(
        self,
        weights: WeightConfig | None = None,
        eval_level: str = "1ply",
        cubeful: bool = True,
        *,
        cube_vig: str | None = None,
        filter_max_moves: int = _UNSET,
        filter_threshold: float = _UNSET,
        parallel_threads: int = 0,
        n_trials: int = _UNSET,
        truncation_depth: int = _UNSET,
        decision_ply: int = _UNSET,
        truncation_ply: int = _UNSET,
        late_ply: int = _UNSET,
        late_threshold: int = _UNSET,
        seed: int = 42,
        bearoff_db: bool | str | None = None,
        models: BatchModels | None = None,
        checker=_UNSET,
        checker_late=_UNSET,
        cube=_UNSET,
        cube_late=_UNSET,
        ultra_late_threshold: int = _UNSET,
        cubeful_trial_moves: bool = True,
        cubeful_late_threshold: int = 0,
        prefilter_threshold: float | None = _UNSET,
        target_se: float = _UNSET,
        max_batches: int = _UNSET,
    ):
        from .batch import _resolve_models

        parallel_threads = _validate_thread_count(parallel_threads, "parallel_threads")
        rollout_only_args = {
            "n_trials": n_trials,
            "truncation_depth": truncation_depth,
            "decision_ply": decision_ply,
            "truncation_ply": truncation_ply,
            "late_ply": late_ply,
            "late_threshold": late_threshold,
            "checker": checker,
            "checker_late": checker_late,
            "cube": cube,
            "cube_late": cube_late,
            "ultra_late_threshold": ultra_late_threshold,
            "target_se": target_se,
            "max_batches": max_batches,
        }
        if eval_level in _TRUNCATED_PRESET_LEVELS:
            disallowed = {
                **rollout_only_args,
                "filter_max_moves": filter_max_moves,
                "filter_threshold": filter_threshold,
            }
            if eval_level == "truncated1":
                disallowed["prefilter_threshold"] = prefilter_threshold
            ignored = [name for name, val in disallowed.items() if val is not _UNSET]
            if ignored:
                raise ValueError(
                    f"eval_level={eval_level!r} is a fixed rollout preset and does not accept "
                    f"{', '.join(ignored)}; use eval_level='rollout' for custom rollout settings"
                )
        elif eval_level in _FIXED_DEPTH_LEVELS:
            disallowed = {
                **rollout_only_args,
                "prefilter_threshold": prefilter_threshold,
            }
            ignored = [name for name, val in disallowed.items() if val is not _UNSET]
            if ignored:
                raise ValueError(
                    f"eval_level={eval_level!r} does not accept rollout options "
                    f"({', '.join(ignored)}); use eval_level='rollout'"
                )

        if filter_max_moves is _UNSET:
            filter_max_moves = 5
        if filter_threshold is _UNSET:
            filter_threshold = 0.08
        if n_trials is _UNSET:
            n_trials = 1296
        if truncation_depth is _UNSET:
            truncation_depth = 0
        if decision_ply is _UNSET:
            decision_ply = 1
        if truncation_ply is _UNSET:
            truncation_ply = -1
        if late_ply is _UNSET:
            late_ply = -1
        if late_threshold is _UNSET:
            late_threshold = 20
        if checker is _UNSET:
            checker = None
        if checker_late is _UNSET:
            checker_late = None
        if cube is _UNSET:
            cube = None
        if cube_late is _UNSET:
            cube_late = None
        if ultra_late_threshold is _UNSET:
            ultra_late_threshold = 9999
        if prefilter_threshold is _UNSET:
            prefilter_threshold = None
        if target_se is _UNSET:
            target_se = 0.0
        if max_batches is _UNSET:
            max_batches = 50

        self._models = _resolve_models(weights, models, bearoff_db)
        self._weights = self._models.weights
        self._cube_vig = _resolve_cube_vig(self._weights, cube_vig)
        self._eval_level = eval_level
        self._cubeful = bool(cubeful)
        self._direct_analyzer: DirectCubefulAnalyzer | None = None
        self._epc_db_path: str | None = None

        if self._weights.strategy_type != "direct_cubeful" and cube_late is not None:
            raise TypeError(
                "cube_late is only supported for direct_cubeful (stage13) rollouts"
            )
        if self._weights.strategy_type == "direct_cubeful":
            if not cubeful:
                raise ValueError(
                    "direct_cubeful models (stage13) model cubeful equity directly and do not support cubeful=False"
                )
            if prefilter_threshold is not None:
                raise ValueError(
                    "prefilter_threshold is not supported by direct_cubeful models (stage13), "
                    "which screen rollout candidates with a fixed 2-ply filter; use "
                    "filter_max_moves and filter_threshold with eval_level='rollout'"
                )
            # Stage 13 trials pick every move by cubeful equity at the configured
            # plies. Accept only values that ask for that.
            if ultra_late_threshold < _DIRECT_MAX_TRIAL_STEPS:
                raise ValueError(
                    f"ultra_late_threshold={ultra_late_threshold!r} is not supported by direct_cubeful "
                    "models (stage13), which have no late drop to 1-ply; use late_ply and "
                    f"late_threshold, or a value >= {_DIRECT_MAX_TRIAL_STEPS} for no drop"
                )
            if cubeful_late_threshold != 0 and cubeful_late_threshold < _DIRECT_MAX_TRIAL_STEPS:
                raise ValueError(
                    f"cubeful_late_threshold={cubeful_late_threshold!r} is not supported by direct_cubeful "
                    "models (stage13), which always pick trial moves by cubeful equity; use 0"
                )
            if not cubeful_trial_moves:
                raise ValueError(
                    "cubeful_trial_moves=False is not supported by direct_cubeful models (stage13), "
                    "which always pick trial moves by cubeful equity"
                )
            self._prefilter_threshold = 0.0
            self._cubeful_trial_moves = True
            self._cubeful_late_threshold = 0
            self._bearoff_db = None
            # Stage 13 never consults the bearoff DB for evaluations.
            # Keep the resolved path available on demand for standalone epc().
            self._epc_db_path = self._models._db_path
            self._analyzer = None
            plies = _direct_rollout_plies(
                eval_level, decision_ply, late_ply, truncation_ply,
                checker, checker_late, cube, cube_late,
            )
            is_ply_mode = eval_level in _FIXED_DEPTH_LEVELS
            shared_engine = self._models.direct_engine() if is_ply_mode else None
            self._direct_analyzer = DirectCubefulAnalyzer(
                weights=self._weights,
                eval_level=eval_level,
                filter_max_moves=filter_max_moves,
                filter_threshold=filter_threshold,
                parallel_threads=parallel_threads,
                n_trials=n_trials,
                truncation_depth=truncation_depth,
                late_threshold=late_threshold,
                seed=seed,
                target_se=target_se,
                max_batches=max_batches,
                engine=shared_engine,
                **plies,
            )
            self._fast_cube_cls = _make_fast_cube_cls(self._direct_analyzer._engine)
            self._fast_move_cls = _make_fast_move_cls(self._direct_analyzer._engine)
            return
        # Two-stage checker_play filter: 1-ply loose cull (prefilter_threshold)
        # then 2-ply TINY. Defaults to 0.15 for truncated2, truncated3, and
        # any non-truncated rollout (eval_level="rollout" with
        # truncation_depth=0); 0.0 (disabled, legacy single-stage 1-ply
        # TINY) elsewhere. Rationale: the rollout is expensive enough at all
        # those levels that pre-rollout filtering is worth the small 2-ply
        # cost; 1T and user-configured truncated rollouts are cheap enough
        # that the extra 2-ply scoring isn't worth it. User-supplied value
        # overrides the per-level default.
        if prefilter_threshold is None:
            is_full_rollout = (
                eval_level == "rollout" and truncation_depth == 0
            )
            if is_full_rollout:
                # Keep the loose stage-1 cull comfortably wider than the
                # final candidate filter so a widened filter_threshold
                # (wide/gigantic search interval) is never strangled by the
                # prefilter. The default filter (0.08) yields the historical
                # 0.15.
                prefilter_threshold = max(0.15, filter_threshold + 0.05)
            elif eval_level in ("truncated2", "truncated3"):
                prefilter_threshold = 0.15
            else:
                prefilter_threshold = 0.0
        self._prefilter_threshold = float(prefilter_threshold)
        # Flag-gated cube-aware trial moves (see ROLLOUT.md). Default
        # False keeps existing rollout behavior. When True, all rollout-based
        # eval levels select trial moves by cubeful equity against the trial's
        # cube state instead of cubeless equity.
        self._cubeful_trial_moves = bool(cubeful_trial_moves)
        # Per-move drop-to-cubeless threshold for full-game rollouts where
        # ultra_late_threshold=9999 keeps cubeful active for ~50 half-moves.
        # 0 = inherit from ultra_late_threshold (no separate drop).
        self._cubeful_late_threshold = int(cubeful_late_threshold)
        self._bearoff_db = self._models.bearoff_db

        if eval_level == "1ply":
            inner: _CubelessBase = _OnePlyAnalyzer(
                self._models, parallel_threads=parallel_threads,
            )
        elif eval_level in ("2ply", "3ply", "4ply"):
            n_plies = int(eval_level[0])
            inner = _MultiPlyAnalyzer(
                self._models, n_plies=n_plies,
                parallel_threads=parallel_threads,
            )
        elif eval_level == "truncated1":
            # 1T: 72 trials (2x36) -- a multiple of 36, so the first roll is
            # exactly stratified. XG Roller's 42 is not, which 2x over-weights
            # 6 ordered first rolls and biases the result (benchmark PR 2.23 ->
            # 0.50 going 42 -> 72). Otherwise XG-Roller-style: trunc-5, 1-ply.
            inner = _RolloutAnalyzer(
                self._models,
                n_trials=72,
                truncation_depth=5,
                decision_ply=1,
                n_threads=parallel_threads,
                seed=seed,
                ultra_late_threshold=2,
                cubeful_trial_moves=self._cubeful_trial_moves,
                cubeful_late_threshold=self._cubeful_late_threshold,
            )
        elif eval_level == "truncated2":
            # 2T: trunc-7, 360 trials. Checker 2-ply on the first ply then
            # 1-ply (late_threshold=1); cube 2-ply throughout; 2-ply truncation
            # eval; no ultra-late 1-ply drop (ultra_late=9999). Beats XG Roller+
            # (benchmark PR 0.89 -> 0.36). Was: late_threshold=2, ultra_late=2,
            # 1-ply late cube + 1-ply truncation eval (the ply-drop economies
            # that cost ~0.5 PR).
            inner = _RolloutAnalyzer(
                self._models,
                n_trials=360,
                truncation_depth=7,
                decision_ply=2,
                truncation_ply=2,
                n_threads=parallel_threads,
                seed=seed,
                late_ply=1,
                late_threshold=1,
                cube=bgbot_cpp.TrialEvalConfig(ply=2),
                ultra_late_threshold=9999,
                cubeful_trial_moves=self._cubeful_trial_moves,
                cubeful_late_threshold=self._cubeful_late_threshold,
                prefilter_threshold=self._prefilter_threshold,
            )
        elif eval_level == "truncated3":
            # 3T: trunc-7, 3-ply early then 2-ply late (ultra_late=9999 disables
            # the 1-ply drop). Closer to XG Roller++. (Was trunc-5 / 1-ply late.)
            inner = _RolloutAnalyzer(
                self._models,
                n_trials=360,
                truncation_depth=7,
                decision_ply=3,
                n_threads=parallel_threads,
                seed=seed,
                late_ply=2,
                late_threshold=2,
                ultra_late_threshold=9999,
                cubeful_trial_moves=self._cubeful_trial_moves,
                cubeful_late_threshold=self._cubeful_late_threshold,
                prefilter_threshold=self._prefilter_threshold,
            )
        elif eval_level == "rollout":
            inner = _RolloutAnalyzer(
                self._models,
                n_trials=n_trials,
                truncation_depth=truncation_depth,
                decision_ply=decision_ply,
                truncation_ply=truncation_ply,
                n_threads=parallel_threads,
                seed=seed,
                late_ply=late_ply,
                late_threshold=late_threshold,
                checker=checker,
                checker_late=checker_late,
                cube=cube,
                ultra_late_threshold=ultra_late_threshold,
                cubeful_trial_moves=self._cubeful_trial_moves,
                cubeful_late_threshold=self._cubeful_late_threshold,
                prefilter_threshold=self._prefilter_threshold,
                target_se=target_se,
                max_batches=max_batches,
                filter_max_moves=filter_max_moves,
                filter_threshold=filter_threshold,
            )
        else:
            raise ValueError(f"Unknown eval_level: {eval_level!r}")

        # Set bearoff DB on inner analyzer and its C++ strategies
        if self._bearoff_db is not None:
            if isinstance(inner, _MultiPlyAnalyzer):
                bgbot_cpp.multipy_set_bearoff_db(inner._strategy_nply, self._bearoff_db)
            elif isinstance(inner, _RolloutAnalyzer):
                bgbot_cpp.rollout_set_bearoff_db(inner._rollout_strategy, self._bearoff_db)
                if inner._strategy_2ply is not None:
                    bgbot_cpp.multipy_set_bearoff_db(inner._strategy_2ply, self._bearoff_db)

        if cubeful:
            self._analyzer = _CubefulAnalyzer(inner)
        else:
            self._analyzer = inner

    @property
    def cube_vig(self) -> str:
        """Configured 1-ply cube-vig estimator ('direct' for Stage 13, 'janowski' for Stage 11R)."""
        return self._cube_vig

    def cancel(self):
        """Request cancellation of an in-progress rollout.

        Thread-safe. Only effective when the analyzer uses rollout evaluation.
        After calling cancel(), the next or in-progress checker_play() or
        cube_action() call will raise :class:`RolloutCancelled`.
        Call :meth:`reset_cancel` before reusing the analyzer.
        """
        if self._direct_analyzer is not None:
            self._direct_analyzer.cancel()
            return
        inner = self._analyzer
        if isinstance(inner, _CubefulAnalyzer):
            inner = inner._inner
        if isinstance(inner, _RolloutAnalyzer):
            inner.cancel()

    def reset_cancel(self):
        """Clear cancellation flag so the analyzer can be reused."""
        if self._direct_analyzer is not None:
            self._direct_analyzer.reset_cancel()
            return
        inner = self._analyzer
        if isinstance(inner, _CubefulAnalyzer):
            inner = inner._inner
        if isinstance(inner, _RolloutAnalyzer):
            inner.reset_cancel()

    def epc(self, board: list[int], player: int = 0) -> float | None:
        """Return Effective Pip Count for a player in a bearoff position.

        EPC = mean_rolls × (49/6), where mean_rolls is the expected number
        of rolls to bear off all checkers (including the upcoming roll).

        Args:
            board: 26-element board array.
            player: 0 = player on roll, 1 = opponent.

        Returns:
            EPC as a float, or None if the position is not in the bearoff DB.
        """
        board = _validate_analysis_board(board)
        if self._direct_analyzer is not None and self._epc_db_path is not None:
            self._bearoff_db = load_bearoff_db(self._epc_db_path)
            self._epc_db_path = None
        if self._bearoff_db is None or not self._bearoff_db.is_bearoff(board):
            return None
        return self._bearoff_db.lookup_epc(board, player)

    def set_seed(self, seed: int) -> None:
        """Reseed the underlying rollout RNG, if this analyzer is rollout-based.

        Used to run independent seeded batches of the same position while
        keeping the rollout SharedPosCache warm (e.g. lockstep target-SE checker
        rollouts). No-op for non-rollout eval levels.
        """
        if self._direct_analyzer is not None:
            self._direct_analyzer.set_seed(seed)
            return
        inner = getattr(self, "_analyzer", None)
        if inner is not None and hasattr(inner, "set_seed"):
            inner.set_seed(seed)

    def checker_play(
        self,
        board: list[int],
        die1: int,
        die2: int,
        cube_value: int = 1,
        cube_owner: str = "centered",
        include_game_plans: bool = False,
        progress_callback: Any | None = None,
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        force_boards: list[list[int]] | None = None,
        finalize_progress: Any | None = None,
    ) -> CheckerPlayResult:
        """Analyze all legal moves for a checker play decision.

        Returns moves sorted by equity (best first). Each move includes
        post-move probabilities and equity difference from the best move.

        Args:
            board: 26-element board array.
            die1, die2: Dice values (1-6).
            cube_value: Current cube value.
            cube_owner: ``'centered'``, ``'player'``, or ``'opponent'``.
            include_game_plans: If True, populate ``player_game_plan`` and
                ``opponent_game_plan`` on each :class:`MoveAnalysis`.
            progress_callback: Optional ``callback(completed, total, partial)``
                for rollout progress.
            finalize_progress: Optional ``callback(completed, total)`` for the
                rollout's finalizing phase, where moves the filter dropped are
                promoted and rolled out one at a time (see
                ``_CubefulAnalyzer.checker_play_analytics``). Reports each
                promotion's own 0 -> n_trials trial arc, restarting per move,
                so a UI can keep a live progress bar through a phase that
                ``progress_callback`` can only report as "past 100%".
            away1: Points player needs to win (0 = money game).
            away2: Points opponent needs to win (0 = money game).
            is_crawford: True if this is the Crawford game.
            jacoby: If True, gammons/backgammons don't count when cube is
                centered (money games only). Auto-disabled for match play.
            max_cube_value: Maximum cube (0 = unlimited), or a power of two >= 2.
            beaver: If True, opponent can beaver after being doubled
                (money games only). Auto-disabled for match play.
            force_boards: Optional list of post-move boards (mover's
                perspective) to always evaluate at the full level, bypassing
                the move filter. Boards that aren't legal candidates are
                ignored. Used by the app's expert re-evaluation so the move a
                player actually made is always scored at the expert level.
        """
        board = _validate_analysis_board(board)
        die1, die2 = _validate_dice(die1, die2)
        jacoby, beaver = _normalize_analyzer_cube_context(
            cube_value, away1, away2, jacoby, beaver, max_cube_value, cube_owner, is_crawford
        )
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 unlimited play")
        if gammonless and (away1 > 0 or away2 > 0):
            raise ValueError("gammonless requires unlimited play")
        if self._direct_analyzer is not None:
            da = self._direct_analyzer
            if da._mode == "ply":
                _notify_thread_budget(
                    "checker_play_1ply" if da._code == 1 else "checker_play_nply",
                    1 if da._code == 1 else da._threads,
                    plies=da._code, cubeful=True,
                )
            else:
                _notify_thread_budget("rollout_evaluate", da._threads, cubeful=True)
            if da._mode == "ply" and not include_game_plans and not gammonless:
                return da._engine.bgbot_checker_play_fast(
                    board, die1, die2, cube_value, cube_owner, away1, away2, is_crawford,
                    jacoby, beaver, max_cube_value, da._code,
                    da._filter_max_moves, da._filter_threshold, force_boards, da._threads,
                    da._level_label, CheckerPlayResult, self._fast_move_cls,
                )
            if da._mode == "ply":
                mode = _gammonless_mode(gammonless)
                eff_jac = False if mode else jacoby
                rows, p78 = da._engine.checker_play_fast(
                    board, die1, die2, cube_value, cube_owner, away1, away2, is_crawford,
                    eff_jac, beaver, max_cube_value, da._code,
                    da._filter_max_moves, da._filter_threshold, force_boards, da._threads,
                    mode,
                )
                moves = []
                for idx, (b_py, eq, eq_diff, eply, p_tup, cl_eq, has_cl, sc, so) in enumerate(rows):
                    pgp, ogp = _classify_move_game_plans(b_py) if include_game_plans else (None, None)
                    moves.append(
                        MoveAnalysis(
                            board=b_py,
                            equity=eq,
                            cubeless_equity=(cl_eq if has_cl else None),
                            probs=(Probabilities(*p_tup) if has_cl else None),
                            equity_diff=eq_diff,
                            eval_level=_eval_ply_to_label(eply),
                            player_game_plan=pgp,
                            opponent_game_plan=ogp,
                            std_error=None,
                            prob_std_errors=None,
                            outcomes=_ArrayLazyIntuitiveCubefulAnalytics(p78, idx, sc, so),
                        )
                    )
                eval_level = moves[0].eval_level if moves else da.level_label
                return CheckerPlayResult(
                    moves=moves,
                    board=board,
                    die1=die1,
                    die2=die2,
                    eval_level=eval_level,
                )
            try:
                dmoves = da.checker_play(
                    board,
                    die1,
                    die2,
                    cube_value=cube_value,
                    cube_owner=cube_owner,
                    away1=away1,
                    away2=away2,
                    is_crawford=is_crawford,
                    jacoby=jacoby,
                    gammonless=gammonless,
                    beaver=beaver,
                    max_cube_value=max_cube_value,
                    force_boards=force_boards,
                    progress=_direct_progress(progress_callback),
                )
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled() from None
            moves = []
            for m in dmoves:
                pgp, ogp = _classify_move_game_plans(m.board) if include_game_plans else (None, None)
                moves.append(
                    MoveAnalysis(
                        board=m.board,
                        equity=m.equity,
                        cubeless_equity=m.cubeless_equity,
                        probs=m.probs,
                        equity_diff=m.equity_diff,
                        eval_level=m.eval_level,
                        player_game_plan=pgp,
                        opponent_game_plan=ogp,
                        std_error=m.std_error,
                        prob_std_errors=None,
                        outcomes=m.outcomes,
                    )
                )
            eval_level = moves[0].eval_level if moves else da.level_label
            return CheckerPlayResult(
                moves=moves,
                board=board,
                die1=die1,
                die2=die2,
                eval_level=eval_level,
            )
        effective_owner = cube_owner if self._cubeful else None
        raw = self._analyzer.checker_play_analytics(
            board, die1, die2, cube_value, effective_owner, progress_callback,
            away1=away1, away2=away2, is_crawford=is_crawford, jacoby=jacoby,
            beaver=beaver, **_cube_limit_kwargs(max_cube_value), force_boards=force_boards,
            finalize_progress=finalize_progress,
        )
        moves = [_dict_to_move_analysis(d, include_game_plans) for d in raw]
        eval_level = moves[0].eval_level if moves else self._eval_level
        return CheckerPlayResult(
            moves=moves, board=board, die1=die1, die2=die2,
            eval_level=eval_level,
        )

    def top_two_promote(
        self, board: list[int], moves: list[MoveAnalysis], *, max_gap: float = 0.010,
        cube_value: int = 1, cube_owner: str = "centered", away1: int = 0,
        away2: int = 0, is_crawford: bool = False, jacoby: bool = True,
        beaver: bool = True, max_cube_value: int = 0,
    ) -> tuple[list[MoveAnalysis], str]:
        """Re-rank two close 2-ply contact moves at 3-ply, using the original root.

        The first two moves must be ordered by descending equity. Ties are allowed.
        Returns the input ranking and "2-ply" for races, forced moves and gaps
        above max_gap. A promotion returns just the two searched candidates.
        """
        if self._direct_analyzer is not None:
            raise ValueError("top_two_promote is only supported for routed (stage11r) analyzers")
        if self._eval_level != "2ply" or not self._cubeful:
            raise ValueError("top_two_promote requires a cubeful 2-ply analyzer")
        board = _validate_analysis_board(board)
        jacoby, beaver = _normalize_analyzer_cube_context(
            cube_value, away1, away2, jacoby, beaver, max_cube_value, cube_owner, is_crawford
        )
        if len(moves) < 2:
            return moves, "2-ply"
        first, second = moves[:2]
        if first.equity < second.equity:
            raise ValueError("the two leading moves must be ranked by descending equity")
        if bgbot_cpp.is_race(board):
            return moves, "2-ply"
        if any(move.eval_level != "2-ply" for move in (first, second)):
            raise ValueError("both leading moves must have 2-ply evaluations")
        if first.equity - second.equity > max_gap:
            return moves, "2-ply"
        inner = self._analyzer._inner
        owner = flip_owner(cube_owner)

        opponent_cube = bgbot_cpp.CubeInfo(
            cube_value, owner, away2, away1, is_crawford, jacoby,
            beaver, max_cube_value, contact_cube_life(3, away1, away2),
            contact_cube_slope(3, away1, away2),
        )
        endpoints = [first.board, second.board]
        _notify_thread_budget(
            "score_checker_endpoints", _resolved_thread_budget(inner._parallel_threads),
            plies=3, cubeful=True,
        )
        scores = bgbot_cpp.score_checker_endpoints(
            board, endpoints, opponent_cube, inner._strategy_1ply, 3, inner._parallel_threads,
        )
        promoted = [
            replace(first if r["board"] == first.board else second,
                    equity=r["equity"], cubeless_equity=r["cubeless_equity"],
                    probs=Probabilities.from_list(r["probs"]), equity_diff=r["equity_diff"],
                    eval_level=r["eval_level"])
            for r in scores
        ]
        return promoted, "3-ply"

    def post_move_analytics(
        self,
        board: list[int],
        cube_owner: str = "centered",
        cube_value: int = 1,
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        progress_callback: Any | None = None,
    ) -> PostMoveAnalysis:
        """Evaluate a post-move position (right before the opponent's turn).

        Returns cubeless probabilities, cubeless equity, and cubeful equity
        from the perspective of the player who just moved. When this analyzer
        was created with ``cubeful=False``, ``cubeful_equity`` equals
        ``cubeless_equity``.

        Args:
            board: 26-element post-move board array (player who moved's perspective).
            cube_owner: ``'centered'``, ``'player'``, or ``'opponent'``.
            cube_value: Current cube value.
            away1: Points player needs to win (0 = money game).
            away2: Points opponent needs to win (0 = money game).
            is_crawford: True if this is the Crawford game.
            jacoby: If True, gammons/backgammons don't count when cube is
                centered (money games only). Auto-disabled for match play.
            beaver: If True, opponent can beaver after being doubled (money
                games only). Auto-disabled for match play.
            max_cube_value: Maximum cube (0 = unlimited), or a power of two >= 2.
            progress_callback: Optional ``callback(completed, total)`` called
                from inside the rollout's worker threads.  Only meaningful for
                rollout eval levels — N-ply and 1-ply paths return synchronously
                and don't emit progress.
        """
        board = _validate_analysis_board(board)
        jacoby, beaver = _normalize_analyzer_cube_context(
            cube_value, away1, away2, jacoby, beaver, max_cube_value, cube_owner, is_crawford
        )
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 unlimited play")
        if gammonless and (away1 > 0 or away2 > 0):
            raise ValueError("gammonless requires unlimited play")
        if self._direct_analyzer is not None:
            try:
                dpm = self._direct_analyzer.post_move_analytics(
                    board,
                    cube_owner=cube_owner,
                    cube_value=cube_value,
                    away1=away1,
                    away2=away2,
                    is_crawford=is_crawford,
                    jacoby=jacoby,
                    gammonless=gammonless,
                    beaver=beaver,
                    max_cube_value=max_cube_value,
                    progress=_direct_progress(progress_callback),
                )
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled() from None
            return PostMoveAnalysis(
                probs=dpm.probs,
                cubeless_equity=dpm.cubeless_equity,
                cubeful_equity=dpm.cubeful_equity,
                eval_level=dpm.eval_level,
                cubeless_se=None,
                cubeful_se=dpm.cubeful_se,
                outcomes=dpm.outcomes,
            )

        inner = self._analyzer
        if isinstance(inner, _CubefulAnalyzer):
            inner = inner._inner

        # Evaluate the post-move board (NN outputs from mover's perspective).
        # When cubeful=True and the inner analyzer is a rollout with cube-aware
        # trial moves enabled, route through cubeful_evaluate_board so the trial
        # loop receives the cube state and selects moves by cubeful equity.
        owner = resolve_owner(cube_owner)
        use_cubeful_rollout = (
            isinstance(inner, _RolloutAnalyzer)
            and self._cubeful
            and self._cubeful_trial_moves
        )

        if isinstance(inner, _MultiPlyAnalyzer):
            n_plies = inner._n_plies
            inner._strategy_nply.clear_cache()
            _notify_thread_budget(
                "multipy_evaluate", inner._strategy_nply.effective_parallel_threads(),
                plies=n_plies, cubeful=False,
            )
            r = inner._strategy_nply.evaluate_board(board, board)
            eval_level = f"{n_plies}-ply"
        elif isinstance(inner, _RolloutAnalyzer):
            inner._check_cancel()
            _notify_thread_budget(
                "rollout_evaluate", inner._parallel_threads,
                cubeful=use_cubeful_rollout,
            )
            try:
                if use_cubeful_rollout:
                    r = inner._rollout_strategy.cubeful_evaluate_board(
                        board, board,
                        cube_value=cube_value, owner=owner,
                        away1=away1, away2=away2, is_crawford=is_crawford,
                        jacoby=jacoby, beaver=beaver,
                        **_cube_limit_kwargs(max_cube_value),
                        progress=progress_callback,
                    )
                else:
                    r = inner._rollout_strategy.evaluate_board(
                        board, board,
                        progress=progress_callback,
                    )
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled()
            eval_level = "Rollout"
        else:
            r = inner._strategy_1ply.evaluate_board(board, board)
            eval_level = "1-ply"

        probs_list = list(r["probs"])
        cl_eq = r["equity"]

        if not self._cubeful:
            cf_eq = cl_eq
        elif use_cubeful_rollout:
            # cubeful_evaluate_board returns cubeful_equity in basis-cube
            # units already (computed from the rollout's own trial paths,
            # including the opponent's optimal cube action at the start of
            # their turn). No post-hoc Janowski needed.
            cf_eq = float(r["cubeful_equity"])
        else:
            # Cubeful equity via post-hoc root Janowski on cubeless probs.
            # Root-Janowski conversion uses the 1-ply money contact cube life
            # across all depths (matching batch_post_move_evaluate).
            cf_eq = _janowski_1ply_equity(
                probs_list, board, owner,
                cube_value=cube_value, away1=away1, away2=away2,
                is_crawford=is_crawford, jacoby=jacoby,
                max_cube_value=max_cube_value,
            )

        return PostMoveAnalysis(
            probs=Probabilities.from_list(probs_list),
            cubeless_equity=cl_eq,
            cubeful_equity=cf_eq,
            eval_level=eval_level,
            cubeless_se=(float(r["std_error"])
                         if isinstance(r, dict) and r.get("std_error") is not None
                         else None),
            cubeful_se=(float(r["cubeful_se"])
                        if isinstance(r, dict) and r.get("cubeful_se") is not None
                        else None),
        )

    def cube_action(
        self,
        board: list[int],
        cube_value: int = 1,
        cube_owner: str = "centered",
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        incl_2ply_details: bool = False,
        progress_callback=None,
    ) -> CubeActionResult:
        """Analyze the cube decision for a pre-roll position.

        Returns cubeful equities for No Double, Double/Take, Double/Pass,
        with the optimal action and pre-roll cubeless probabilities. Rollouts
        also report ``equity_double_gap_se`` for the paired difference
        ``equity_dt - equity_nd`` across shared trials.

        Args:
            board: 26-element board array.
            cube_value: Current cube value.
            cube_owner: ``'centered'``, ``'player'``, or ``'opponent'``.
            away1: Points player needs to win (0 = money game).
            away2: Points opponent needs to win (0 = money game).
            is_crawford: True if this is the Crawford game.
            jacoby: If True, gammons/backgammons don't count when cube is
                centered (money games only). Auto-disabled for match play.
            max_cube_value: Maximum cube (0 = unlimited), or a power of two >= 2.
            beaver: If True, opponent can beaver (redouble while retaining
                ownership) after being doubled. Money games only.
                Auto-disabled for match play.
            incl_2ply_details: If True, include per-roll details for the
                first two turns under both ND and DT scenarios. Requires
                2-ply or higher evaluation. At 2-ply only the player-roll
                level is captured (per-roll equities at 1-ply, no
                opponent_rolls); the headline equities match the plain
                2-ply call.
        """
        board = _validate_analysis_board(board)
        jacoby, beaver = _normalize_analyzer_cube_context(
            cube_value, away1, away2, jacoby, beaver, max_cube_value, cube_owner, is_crawford
        )
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 unlimited play")
        if gammonless and (away1 > 0 or away2 > 0):
            raise ValueError("gammonless requires unlimited play")
        if self._direct_analyzer is not None:
            da = self._direct_analyzer
            if da._mode == "ply":
                _notify_thread_budget(
                    "cube_decision_1ply" if da._code == 1 else "cube_decision_nply",
                    1 if da._code == 1 else da._threads,
                    plies=da._code, cubeful=True,
                )
            else:
                _notify_thread_budget("rollout_evaluate", da._threads, cubeful=True)
            if da._mode == "ply" and not incl_2ply_details and not gammonless:
                return da._engine.bgbot_cube_action_fast(
                    board, cube_value, cube_owner, away1, away2, is_crawford,
                    jacoby, beaver, max_cube_value, da._code, da._threads,
                    da._level_label, self._fast_cube_cls,
                )
            try:
                dca = da.cube_action(
                    board,
                    cube_value=cube_value,
                    cube_owner=cube_owner,
                    away1=away1,
                    away2=away2,
                    is_crawford=is_crawford,
                    jacoby=jacoby,
                    gammonless=gammonless,
                    beaver=beaver,
                    max_cube_value=max_cube_value,
                    incl_2ply_details=incl_2ply_details,
                    progress=_direct_progress(progress_callback),
                )
            except bgbot_cpp.RolloutCancelled:
                raise RolloutCancelled() from None
            return CubeActionResult(
                probs=dca.probs,
                cubeless_equity=dca.cubeless_equity,
                equity_nd=dca.equity_nd,
                equity_dt=dca.equity_dt,
                equity_dp=dca.equity_dp,
                should_double=dca.should_double,
                should_take=dca.should_take,
                optimal_equity=dca.optimal_equity,
                optimal_action=_optimal_action(
                    dca.should_double, dca.should_take, dca.is_beaver
                ),
                eval_level=dca.eval_level,
                is_beaver=dca.is_beaver,
                equity_dt_unbeavered=None if dca.is_beaver else dca.equity_dt,
                cubeless_se=None,
                equity_nd_se=dca.equity_nd_se,
                equity_dt_se=dca.equity_dt_se,
                equity_dt_unbeavered_se=None,
                equity_double_gap_se=dca.equity_double_gap_se,
                details=dca.details,
                outcomes_nd=dca.outcomes_nd,
                outcomes_dt=dca.outcomes_dt,
                outcomes_optimal=dca.outcomes_optimal,
            )
        raw = self._analyzer.cube_action_analytics(
            board, cube_value, cube_owner,
            progress_callback=progress_callback,
            away1=away1, away2=away2, is_crawford=is_crawford,
            jacoby=jacoby, beaver=beaver, **_cube_limit_kwargs(max_cube_value),
            incl_2ply_details=incl_2ply_details,
        )
        probs = Probabilities.from_list(raw["probs"])
        is_beaver = raw.get("is_beaver", False)
        return CubeActionResult(
            probs=probs,
            cubeless_equity=raw["cubeless_equity"],
            equity_nd=raw["equity_nd"],
            equity_dt=raw["equity_dt"],
            equity_dp=raw["equity_dp"],
            should_double=raw["should_double"],
            should_take=raw["should_take"],
            optimal_equity=raw["optimal_equity"],
            optimal_action=_optimal_action(
                raw["should_double"], raw["should_take"], is_beaver),
            eval_level=raw["eval_level"],
            is_beaver=is_beaver,
            equity_dt_unbeavered=raw.get("equity_dt_unbeavered", raw["equity_dt"]),
            cubeless_se=raw.get("cubeless_se"),
            equity_nd_se=raw.get("equity_nd_se"),
            equity_dt_se=raw.get("equity_dt_se"),
            equity_dt_unbeavered_se=raw.get("equity_dt_unbeavered_se"),
            equity_double_gap_se=raw.get("equity_double_gap_se"),
            details=raw.get("details"),
        )

    def cube_decision(
        self,
        board: list[int],
        cube_value: int = 1,
        cube_owner: str = "centered",
        *,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
    ) -> CubeDecisionResult:
        """The cube decision alone: what :meth:`cube_action` returns minus the
        cubeless probabilities and their equity.

        At 2-ply and deeper ``cube_action`` runs a second, cubeless N-ply
        search for those fields after the cube tree has decided; this skips
        it, which saves about half of a 2-ply call and two thirds of a 3-ply
        one. Equities and flags equal ``cube_action``'s. At 1-ply and the
        rollout levels it is ``cube_action`` with those fields dropped.
        Arguments as in :meth:`cube_action`.
        """
        board = _validate_analysis_board(board)
        jacoby, beaver = _normalize_analyzer_cube_context(
            cube_value, away1, away2, jacoby, beaver, max_cube_value, cube_owner, is_crawford
        )
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 unlimited play")
        if gammonless and (away1 > 0 or away2 > 0):
            raise ValueError("gammonless requires unlimited play")
        if self._direct_analyzer is not None:
            ca = self.cube_action(
                board, cube_value, cube_owner,
                away1=away1, away2=away2, is_crawford=is_crawford,
                jacoby=jacoby, gammonless=gammonless, beaver=beaver,
                max_cube_value=max_cube_value,
            )
            return CubeDecisionResult(
                equity_nd=ca.equity_nd,
                equity_dt=ca.equity_dt,
                equity_dp=ca.equity_dp,
                should_double=ca.should_double,
                should_take=ca.should_take,
                optimal_equity=ca.optimal_equity,
                optimal_action=ca.optimal_action,
                eval_level=ca.eval_level,
                is_beaver=ca.is_beaver,
                equity_dt_unbeavered=ca.equity_dt_unbeavered,
            )
        kw = dict(away1=away1, away2=away2, is_crawford=is_crawford, jacoby=jacoby,
                  beaver=beaver, **_cube_limit_kwargs(max_cube_value))
        inner = getattr(self._analyzer, "_inner", self._analyzer)
        if isinstance(inner, _MultiPlyAnalyzer):
            raw = inner.cube_action_analytics(board, cube_value, cube_owner,
                                              decision_only=True, **kw)
        else:
            raw = self._analyzer.cube_action_analytics(board, cube_value, cube_owner, **kw)
        is_beaver = raw.get("is_beaver", False)
        return CubeDecisionResult(
            equity_nd=raw["equity_nd"],
            equity_dt=raw["equity_dt"],
            equity_dp=raw["equity_dp"],
            should_double=raw["should_double"],
            should_take=raw["should_take"],
            optimal_equity=raw["optimal_equity"],
            optimal_action=_optimal_action(raw["should_double"], raw["should_take"], is_beaver),
            eval_level=raw["eval_level"],
            is_beaver=is_beaver,
            equity_dt_unbeavered=raw.get("equity_dt_unbeavered", raw["equity_dt"]),
        )

    def record_paths(
        self,
        board: list[int],
        cube_value: int = 1,
        cube_owner: str = "centered",
        *,
        basis_cube_value: int | None = None,
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        progress_callback: Any | None = None,
    ) -> dict:
        """Play ``n_trials`` games of one cubeful branch out and return them as flat numpy arrays.

        Requires a full rollout (``eval_level='rollout'``, ``truncation_depth=0``)
        and a positive multiple of 36 trials.
        """
        board = _validate_analysis_board(board)
        jacoby, beaver = _normalize_analyzer_cube_context(
            cube_value, away1, away2, jacoby, beaver, max_cube_value, cube_owner, is_crawford
        )
        if gammonless and self._direct_analyzer is None:
            raise ValueError("gammonless requires Stage 13 unlimited play")
        if gammonless and (away1 > 0 or away2 > 0):
            raise ValueError("gammonless requires unlimited play")
        if self._direct_analyzer is None:
            raise ValueError("record_paths is only supported for direct_cubeful (stage13) rollout analyzers")
        direct = self._direct_analyzer
        if direct._mode != "rollout" or direct._code != 0:
            raise ValueError("record_paths requires eval_level='rollout'")
        if direct._truncation_depth != 0:
            raise ValueError("record_paths requires truncation_depth=0")
        basis = int(cube_value if basis_cube_value is None else basis_cube_value)
        mode = _gammonless_mode(gammonless)
        eff_jac = False if mode else jacoby
        try:
            return direct.engine.record_paths(
                board, int(cube_value), resolve_owner(cube_owner),
                away1, away2, is_crawford, eff_jac, beaver, max_cube_value,
                basis, direct._n_trials, direct._seed, direct._threads,
                direct._decision_ply, direct._late_ply, direct._late_threshold,
                direct._cube_ply, direct._cube_late_ply, direct._truncation_ply,
                progress_callback, mode,
            )
        except bgbot_cpp.RolloutCancelled:
            raise RolloutCancelled() from None

    def roll_luck(
        self,
        board: list[int],
        die1: int,
        die2: int,
        *,
        cube_value: int = 1,
        cube_owner: str = "centered",
        away1: int = 0,
        away2: int = 0,
        is_crawford: bool = False,
        jacoby: bool = True,
        gammonless: bool | str = False,
        beaver: bool = True,
        max_cube_value: int = 0,
        is_opening_roll: bool = False,
    ) -> LuckResult | None:
        """Compute how lucky ``(die1, die2)`` was from ``board``.

        Convenience wrapper: runs the cube analysis this analyzer's eval level
        implies (with per-roll details) and computes luck from it. Callers that
        already hold a ``cube_action(incl_2ply_details=True)`` result should call
        :func:`neongammon.roll_luck` on it directly to avoid a second evaluation.

        ``is_opening_roll=True`` excludes doubles (an opening roll has 15 rolls,
        not 21). Returns ``None`` on a degenerate position. See
        :func:`neongammon.luck.roll_luck` for the meaning of the result.
        """
        die1, die2 = _validate_dice(die1, die2)
        cube = self.cube_action(
            board, cube_value, cube_owner,
            away1=away1, away2=away2, is_crawford=is_crawford,
            jacoby=jacoby, gammonless=gammonless, beaver=beaver,
            max_cube_value=max_cube_value,
            incl_2ply_details=True,
        )
        return _roll_luck(cube, die1, die2, is_opening_roll=is_opening_roll)


def create_analyzer(
    level: str = "1ply",
    weights: WeightConfig | None = None,
    cubeful: bool = True,
    **kwargs: Any,
) -> BgBotAnalyzer:
    """Convenience factory for creating analyzers."""
    return BgBotAnalyzer(weights=weights, eval_level=level, cubeful=cubeful, **kwargs)
