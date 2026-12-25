# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Tests for Stage 13 (DCFN v6.3 Direct Cubeful Engine, 78-way 1..32+ outcomes)."""
from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, fields, replace
import multiprocessing
import os
import pickle
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import bgbot_cpp
from neongammon import (
    CUBE_LABELS,
    MODELS,
    PRODUCTION_MODEL,
    STARTING_BOARD,
    BatchModels,
    BgBotAnalyzer,
    CubeActionResult,
    DirectCubefulAnalyzer,
    IntuitiveCubefulAnalytics,
    MoveAnalysis,
    Probabilities,
    RolloutCancelled,
    TrialEvalConfig,
    WeightConfig,
    batch_checker_play,
    batch_cube_action,
    batch_cube_action_nply,
    batch_evaluate,
    batch_post_move_evaluate,
    flip_board,
    is_direct_cubeful_model,
    simulate_game,
    simulate_match,
)
from neongammon.direct_cubeful import _lazy_probs78, resolve_direct_weights

CONTACT = [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0]
RACE = [0, 6, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -2, 0, -2, 0, 0, 0, -1, -5, -5, 0, 0, 0, 0, 0]
SNAKE = [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 2, 3, 3, 2, 2, 1, -7, -7, 0]
BEAROFF = [0, 1, 0, 2, 3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -6, -3, -2, -2, 0, 0, 0]


def _w13() -> WeightConfig:
    return WeightConfig.from_model("stage13")


def _assert_valid_outcomes78(out: IntuitiveCubefulAnalytics) -> None:
    assert isinstance(out, IntuitiveCubefulAnalytics)
    assert len(out.probs78) == 78
    assert len(out.probs14) == 14
    assert len(out.cube_probs) == 6
    assert tuple(out.by_cube.keys()) == CUBE_LABELS
    assert all(p >= -1e-6 for p in out.probs78)
    assert sum(out.probs78) == pytest.approx(1.0, abs=1e-4)
    assert sum(out.probs14) == pytest.approx(1.0, abs=1e-4)
    assert sum(out.cube_probs) == pytest.approx(1.0, abs=1e-4)
    assert out.win + out.loss == pytest.approx(1.0, abs=1e-4)
    assert (
        out.win_by_pass + out.single_win + out.gammon_only_win + out.bg_win
    ) == pytest.approx(out.win, abs=1e-4)
    assert (
        out.loss_by_pass + out.single_loss + out.gammon_only_loss + out.bg_loss
    ) == pytest.approx(out.loss, abs=1e-4)
    assert out.gammon_win == pytest.approx(out.gammon_only_win + out.bg_win, abs=1e-5)
    assert out.gammon_loss == pytest.approx(out.gammon_only_loss + out.bg_loss, abs=1e-5)
    assert (
        out.final_owner_centered + out.final_owner_player + out.final_owner_opponent
    ) == pytest.approx(1.0, abs=1e-4)
    assert out.expected_final_cube >= float(min(out.start_cube, 32)) - 1e-4
    summary = out.format_summary()
    assert "Settled Cube" in summary


def _assert_valid_probs5(p: Probabilities | None, cl_eq: float | None, *, is_match: bool = False) -> None:
    assert isinstance(p, Probabilities)
    assert cl_eq is not None
    assert 0.0 <= p.win <= 1.0
    assert 0.0 <= p.backgammon_win <= p.gammon_win <= p.win + 1e-6
    assert 0.0 <= p.backgammon_loss <= p.gammon_loss <= (1.0 - p.win) + 1e-6
    if not is_match:
        assert cl_eq == pytest.approx(p.equity, abs=1e-5)
    else:
        assert -4.0 <= cl_eq <= 4.0


def test_stage13_simd_backend_apple_silicon():
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert bgbot_cpp.DCFN_SIMD_BACKEND == "neon_i8mm_fp16"


@pytest.mark.parametrize("env, requested, expected", [
    (None, 0, 8), ("3", 0, 3), ("3", 1, 1), ("3", 5, 5),
    ("0", 0, 8), ("invalid", 0, 8),
])
def test_stage13_rollout_thread_budget(monkeypatch, env, requested, expected):
    monkeypatch.setattr("neongammon.strategies.os.cpu_count", lambda: 8)
    if env is None:
        monkeypatch.delenv("BGBOT_MULTIPLY_THREADS", raising=False)
    else:
        monkeypatch.setenv("BGBOT_MULTIPLY_THREADS", env)
    analyzer = BgBotAnalyzer(weights=_w13(), eval_level="truncated2", parallel_threads=requested)
    assert analyzer._direct_analyzer._threads == expected


def test_stage13_is_production_default():
    assert PRODUCTION_MODEL == "stage13"
    assert "stage13" in MODELS
    assert "stage11r" in MODELS
    assert is_direct_cubeful_model("stage13") is True
    assert is_direct_cubeful_model("stage11r") is False

    w = _w13()
    assert isinstance(w, WeightConfig)
    w.validate(verify_hashes=True)
    assert w.strategy_type == "direct_cubeful"
    assert w.plan_names == ("unified_dcfn",)
    assert len(w.weight_paths_list) == 1
    assert w.hidden_sizes_list == [160]
    total_bytes = sum(Path(p).stat().st_size for p in w.weight_paths_list)
    assert 2_000_000 < total_bytes < 25_000_000


def test_stage13_invariants_direct_cubeful_readout_probs_no_bearoff_db_and_direct_parity():
    w13 = _w13()

    with pytest.raises(ValueError, match="cubeful=False"):
        BgBotAnalyzer(weights=w13, cubeful=False)

    with pytest.raises(ValueError, match="cube_vig"):
        BgBotAnalyzer(weights=w13, cube_vig="janowski")

    az = BgBotAnalyzer(weights=w13, eval_level="1ply")
    daz = DirectCubefulAnalyzer(eval_level="1ply")

    assert az._bearoff_db is None
    assert az.epc(BEAROFF) is not None
    assert BgBotAnalyzer(weights=w13, bearoff_db=False).epc(BEAROFF) is None
    assert az.cube_vig == "direct"
    assert BatchModels.from_analyzer(az).weights == w13

    for b in (STARTING_BOARD, CONTACT, RACE, SNAKE, BEAROFF):
        ca = az.cube_action(b)
        dca = daz.cube_action(b)
        cd = az.cube_decision(b)
        _assert_valid_probs5(ca.probs, ca.cubeless_equity)
        _assert_valid_probs5(dca.probs, dca.cubeless_equity)
        assert ca.probs.to_list() == pytest.approx(dca.probs.to_list(), abs=1e-6)
        assert ca.cubeless_equity == pytest.approx(dca.cubeless_equity, abs=1e-6)
        if b is BEAROFF:
            assert ca.probs.backgammon_win == 0.0
            assert ca.probs.backgammon_loss == 0.0
        assert ca.equity_nd == pytest.approx(dca.equity_nd, abs=1e-6)
        assert ca.equity_dt == pytest.approx(dca.equity_dt, abs=1e-6)
        assert ca.optimal_equity == pytest.approx(dca.optimal_equity, abs=1e-6)
        assert cd.equity_nd == pytest.approx(ca.equity_nd, abs=1e-6)
        assert cd.equity_dt == pytest.approx(ca.equity_dt, abs=1e-6)
        assert cd.optimal_action == ca.optimal_action
        _assert_valid_outcomes78(ca.outcomes_nd)
        _assert_valid_outcomes78(ca.outcomes_dt)
        _assert_valid_outcomes78(ca.outcomes_optimal)

        chk = az.checker_play(b, 5, 3, include_game_plans=True)
        dchk = daz.checker_play(b, 5, 3)
        assert len(chk.moves) == len(dchk)
        for m, dm in zip(chk.moves, dchk, strict=True):
            _assert_valid_probs5(m.probs, m.cubeless_equity)
            _assert_valid_probs5(dm.probs, dm.cubeless_equity)
            assert m.probs.to_list() == pytest.approx(dm.probs.to_list(), abs=1e-6)
            assert m.cubeless_equity == pytest.approx(dm.cubeless_equity, abs=1e-6)
            assert m.player_game_plan is not None
            assert m.opponent_game_plan is not None
            assert m.equity == pytest.approx(dm.equity, abs=1e-6)
            _assert_valid_outcomes78(m.outcomes)


@pytest.mark.parametrize(
    "rules",
    [
        dict(),
        dict(jacoby=False, beaver=False),
        dict(cube_value=2, cube_owner="player"),
        dict(cube_value=2, cube_owner="opponent", max_cube_value=4),
        dict(away1=1, away2=3, is_crawford=True),
        dict(away1=2, away2=4, cube_value=1, cube_owner="centered"),
        dict(away1=5, away2=3, cube_value=2, cube_owner="player"),
        dict(away1=3, away2=7, cube_value=2, cube_owner="opponent", max_cube_value=4),
        dict(away1=28, away2=26, cube_value=1, cube_owner="centered"),
    ],
)
@pytest.mark.parametrize("board", [STARTING_BOARD, CONTACT, RACE, SNAKE, BEAROFF])
def test_stage13_1ply_scalar_batch_and_post_move_parity(board, rules):
    w13 = _w13()
    az = BgBotAnalyzer(weights=w13, eval_level="1ply")
    batch_kw = {k: rules[k] for k in ("jacoby", "beaver") if k in rules}
    pos_rules = {k: v for k, v in rules.items() if k not in ("jacoby", "beaver")}

    is_match = rules.get("away1", 0) > 0 or rules.get("away2", 0) > 0
    ca = az.cube_action(board, **rules)
    bca = batch_cube_action([dict(board=list(board), **pos_rules)], weights=w13, **batch_kw)[0]
    _assert_valid_probs5(ca.probs, ca.cubeless_equity, is_match=is_match)
    _assert_valid_probs5(bca.probs, bca.cubeless_equity, is_match=is_match)
    assert ca.probs.to_list() == pytest.approx(bca.probs.to_list(), abs=2e-6)
    assert ca.cubeless_equity == pytest.approx(bca.cubeless_equity, abs=2e-6)
    assert ca.optimal_action == bca.optimal_action
    assert ca.equity_nd == pytest.approx(bca.equity_nd, abs=2e-6)
    assert ca.equity_dt == pytest.approx(bca.equity_dt, abs=2e-6)
    assert ca.optimal_equity == pytest.approx(bca.optimal_equity, abs=2e-6)
    assert ca.outcomes_optimal.probs78 == pytest.approx(bca.outcomes_optimal.probs78, abs=2e-6)

    ev = batch_evaluate([dict(board=list(board), **pos_rules)], weights=w13, **batch_kw)[0]
    _assert_valid_probs5(ev.probs, ev.cubeless_equity, is_match=is_match)
    assert ev.probs.to_list() == pytest.approx(ca.probs.to_list(), abs=2e-6)
    assert ev.cubeless_equity == pytest.approx(ca.cubeless_equity, abs=2e-6)
    assert ev.cubeful_equity == pytest.approx(ca.equity_nd, abs=2e-6)
    _assert_valid_outcomes78(ev.outcomes_optimal)

    bnply = batch_cube_action_nply(
        [dict(board=list(board), **pos_rules)], eval_level="1ply", weights=w13, **batch_kw
    )[0]
    assert bnply.equity_nd == pytest.approx(ca.equity_nd, abs=2e-6)
    assert bnply.equity_dt == pytest.approx(ca.equity_dt, abs=2e-6)
    bnply_dec = batch_cube_action_nply(
        [dict(board=list(board), **pos_rules)],
        eval_level="1ply", weights=w13, decision_only=True, **batch_kw,
    )[0]
    assert bnply_dec.optimal_action == ca.optimal_action

    flipped_owner = {"centered": "centered", "player": "opponent", "opponent": "player"}[
        rules.get("cube_owner", "centered")
    ]
    post_rules = dict(rules)
    post_rules["cube_owner"] = flipped_owner
    if "away1" in post_rules:
        post_rules["away1"], post_rules["away2"] = rules["away2"], rules["away1"]
    post_pos_rules = {k: v for k, v in post_rules.items() if k not in ("jacoby", "beaver")}

    pm = az.post_move_analytics(flip_board(list(board)), **post_rules)
    bpm = batch_post_move_evaluate(
        [dict(board=flip_board(list(board)), **post_pos_rules)], weights=w13, **batch_kw
    )[0]
    _assert_valid_probs5(pm.probs, pm.cubeless_equity, is_match=is_match)
    _assert_valid_probs5(bpm.probs, bpm.cubeless_equity, is_match=is_match)
    assert pm.probs.to_list() == pytest.approx(bpm.probs.to_list(), abs=2e-6)
    assert pm.cubeless_equity == pytest.approx(-ca.cubeless_equity, abs=2e-5)
    assert bpm.cubeless_equity == pytest.approx(pm.cubeless_equity, abs=2e-6)
    assert pm.cubeful_equity == pytest.approx(-ca.optimal_equity, abs=2e-6)
    assert bpm.cubeful_equity == pytest.approx(pm.cubeful_equity, abs=2e-6)
    assert pm.outcomes.probs78 == pytest.approx(
        ca.outcomes_optimal.flip_perspective().probs78, abs=2e-6
    )
    assert bpm.outcomes.probs78 == pytest.approx(pm.outcomes.probs78, abs=2e-6)

    chk = az.checker_play(board, 3, 1, **rules)
    bchk = batch_checker_play(
        [dict(board=list(board), die1=3, die2=1, **pos_rules)], weights=w13, **batch_kw
    )[0]
    assert len(chk.moves) == len(bchk.moves)
    if chk.moves:
        assert chk.moves[0].board == bchk.moves[0].board
        for m_s, m_b in zip(chk.moves, bchk.moves, strict=True):
            _assert_valid_probs5(m_s.probs, m_s.cubeless_equity, is_match=is_match)
            _assert_valid_probs5(m_b.probs, m_b.cubeless_equity, is_match=is_match)
            assert m_s.probs.to_list() == pytest.approx(m_b.probs.to_list(), abs=1e-5)
            assert m_s.cubeless_equity == pytest.approx(m_b.cubeless_equity, abs=1e-5)
            assert m_s.equity == pytest.approx(m_b.equity, abs=1e-5)
            assert m_s.outcomes.probs78 == pytest.approx(m_b.outcomes.probs78, abs=1e-5)


def test_stage13_structural_cube_state_masks_out_to_32():
    w13 = _w13()
    az = BgBotAnalyzer(weights=w13, eval_level="1ply")

    # 1. Jacoby centered 1-cube: unturned 1-cube gammon/BG buckets must be strictly 0
    ca_jac = az.cube_action(CONTACT, cube_value=1, cube_owner="centered", jacoby=True, beaver=True)
    p78_jac = ca_jac.outcomes_nd.probs78
    assert p78_jac[2] == 0.0 and p78_jac[3] == 0.0
    assert p78_jac[6] == 0.0 and p78_jac[7] == 0.0

    # 2. Capped cube max_cube_value=4: settled cubes 8, 16, 32+ must be strictly 0
    ca_cap = az.cube_action(CONTACT, cube_value=1, cube_owner="centered", max_cube_value=4)
    for high_lbl in ("8", "16", "32+"):
        assert ca_cap.outcomes_optimal.by_cube[high_lbl].prob == 0.0

    # 3. Crawford game: cube stays strictly at 1, zero passes
    ca_craw = az.cube_action(CONTACT, away1=1, away2=3, is_crawford=True)
    assert ca_craw.outcomes_optimal.by_cube["1"].prob == pytest.approx(1.0, abs=1e-6)
    assert ca_craw.outcomes_optimal.settled_by_pass == 0.0

    # 4. Player owns 2-cube with beaver=False: cube=1 impossible, alternating cube ownership
    ca_alt = az.cube_action(CONTACT, cube_value=2, cube_owner="player", beaver=False)
    out_nd = ca_alt.outcomes_nd
    assert out_nd.by_cube["1"].prob == 0.0
    assert out_nd.by_cube["2"].owner_opponent == 0.0
    assert out_nd.by_cube["4"].owner_player == 0.0
    assert out_nd.by_cube["8"].owner_opponent == 0.0


@pytest.mark.parametrize("level", ["2ply", "3ply", "4ply", "truncated1", "rollout"])
def test_stage13_multipy_rollout_and_force_boards(level):
    w13 = _w13()
    extra_kw = dict(n_trials=36, truncation_depth=5) if level == "rollout" else {}
    az = BgBotAnalyzer(weights=w13, eval_level=level, parallel_threads=4, **extra_kw)

    ca = az.cube_action(SNAKE, away1=3, away2=5)
    assert -3.0 <= ca.optimal_equity <= 3.0
    _assert_valid_probs5(ca.probs, ca.cubeless_equity, is_match=True)
    _assert_valid_outcomes78(ca.outcomes_optimal)
    if level in ("truncated1", "rollout"):
        assert ca.eval_level == "Rollout"
        assert ca.equity_nd_se is not None
        assert ca.equity_double_gap_se is not None
    else:
        assert ca.eval_level == f"{level[0]}-ply"

    # Force the worst 1-ply candidate so force_boards promotion is exercised
    az1 = BgBotAnalyzer(weights=w13, eval_level="1ply")
    mvs1 = az1.checker_play(CONTACT, 4, 2).moves
    worst_board = mvs1[-1].board
    chk = az.checker_play(CONTACT, 4, 2, force_boards=[worst_board])
    assert len(chk.moves) == len(mvs1)
    forced_entry = next(m for m in chk.moves if m.board == worst_board)
    expected_lvl = "Rollout" if level in ("truncated1", "rollout") else f"{level[0]}-ply"
    assert forced_entry.eval_level == expected_lvl
    _assert_valid_probs5(forced_entry.probs, forced_entry.cubeless_equity, is_match=False)
    _assert_valid_outcomes78(forced_entry.outcomes)


def test_stage13_roll_luck_and_simulation_end_to_end():
    w13 = _w13()
    az2 = BgBotAnalyzer(weights=w13, eval_level="2ply", parallel_threads=4)
    luck = az2.roll_luck(CONTACT, 6, 6)
    assert luck is not None
    assert len(luck.per_roll) == 21
    assert -3.0 <= luck.luck <= 3.0

    az1 = BgBotAnalyzer(weights=w13, eval_level="1ply")
    g_res = simulate_game(seed=101, players=(az1, az1))
    assert g_res["winner"] in (1, 2)
    assert g_res["points"] >= 1

    m_res = simulate_match(match_length=3, seed=202, players=(az1, az1))
    assert m_res["winner"] in (1, 2)
    assert max(m_res["final_scores"]) >= 3


def test_stage13_rollout_plies_follow_rollout_resolution():
    from neongammon.facade import _direct_rollout_plies

    T = TrialEvalConfig
    assert _direct_rollout_plies("rollout", 1, -1, -1, T(ply=3), None, T(ply=2), None) == dict(
        decision_ply=3, late_ply=3, truncation_ply=1, cube_ply=2, cube_late_ply=2)
    assert _direct_rollout_plies("rollout", 3, 2, -1, None, None, None, None) == dict(
        decision_ply=3, late_ply=2, truncation_ply=3, cube_ply=3, cube_late_ply=2)
    assert _direct_rollout_plies("rollout", 1, -1, 2, T(ply=3), T(ply=2), T(ply=4), T(ply=1)) == dict(
        decision_ply=3, late_ply=2, truncation_ply=2, cube_ply=4, cube_late_ply=1)
    assert _direct_rollout_plies("truncated3", 1, -1, -1, T(ply=4), None, T(ply=4), None) == dict(
        decision_ply=1, late_ply=-1, truncation_ply=-1)
    with pytest.raises(ValueError, match="truncated rollout"):
        _direct_rollout_plies("rollout", 1, -1, -1, T(ply=3), None, T(rollout_trials=72), None)


def test_stage13_rollout_cube_depth_changes_the_rollout():
    w13 = _w13()
    board = [0, 2, 0, 2, 2, -2, 4, 0, 2, 0, 0, 0, -2, 3, 0, 0, 0, -2, 0, -4, -2, 0, 0, -2, -1, 0]

    def nd_dt(cube_ply):
        az = BgBotAnalyzer(
            weights=w13, eval_level="rollout", parallel_threads=4, n_trials=72,
            truncation_depth=0, decision_ply=1,
            checker=TrialEvalConfig(ply=1), cube=TrialEvalConfig(ply=cube_ply),
        )
        ca = az.cube_action(board)
        return ca.equity_nd, ca.equity_dt

    assert nd_dt(1) == nd_dt(1)
    assert nd_dt(1) != nd_dt(2)


def test_stage13_capped_search_is_independent_of_analyzer_identity():
    w13 = _w13()
    results = []
    for _ in range(18):
        az = BgBotAnalyzer(weights=w13, eval_level="2ply", parallel_threads=1)
        cd = az.cube_action(CONTACT, max_cube_value=64)
        results.append((cd.equity_nd, cd.equity_dt, cd.should_double))
    assert len(set(results)) == 1


@pytest.mark.parametrize("level", ["2ply", "3ply", "4ply"])
@pytest.mark.parametrize("rules", [{"max_cube_value": 64}, {"away1": 3, "away2": 5}, {}])
def test_stage13_roll_details_reconstruct_search(level, rules):
    az = BgBotAnalyzer(weights=_w13(), eval_level=level, parallel_threads=4)
    cd = az.cube_action(CONTACT, incl_2ply_details=True, **rules)
    fast = az.cube_action(CONTACT, **rules)
    for key in ("nd", "dt"):
        rows = cd.details[key]
        assert len(rows) == 21
        assert all(len(r["checkers"]) == 26 and len(r["probs"]) == 5 for r in rows)
        avg = sum(r["cubeful_equity"] * (1 if r["die1"] == r["die2"] else 2)
                  for r in rows) / 36
        assert avg == pytest.approx(getattr(fast, "equity_" + key), abs=2e-6)


# The next player to roll owns the cube, and a win at the current cube already
# gives the other player the match. Doubling then risks nothing.
FREE_DOUBLES = [
    dict(cube_value=2, cube_owner="opponent", away1=2, away2=5),
    dict(cube_value=2, cube_owner="opponent", away1=2, away2=3),
    dict(cube_value=4, cube_owner="opponent", away1=4, away2=7),
    dict(cube_value=1, cube_owner="centered", away1=1, away2=4),
]


@pytest.mark.parametrize("cube", FREE_DOUBLES)
@pytest.mark.parametrize("board", [STARTING_BOARD, CONTACT, flip_board(CONTACT), RACE, BEAROFF])
def test_stage13_1ply_plays_value_a_free_double_like_the_cube_decision(board, cube):
    az = BgBotAnalyzer(weights=_w13(), eval_level="1ply")
    for dice in ((3, 1), (6, 5), (4, 4)):
        for move in az.checker_play(board, *dice, **cube).moves:
            after = az.post_move_analytics(move.board, **cube)
            assert move.equity == pytest.approx(after.cubeful_equity, abs=1e-5)
            assert move.outcomes.probs78 == pytest.approx(after.outcomes.probs78, abs=1e-5)


def test_stage13_1ply_breaks_ties_between_passed_free_doubles():
    # Every play lets the opponent cash, so all are worth a pass. The best one
    # leaves the double closest to a take.
    board = [0, 2, 2, 2, 2, 0, 2, 0, 1, 0, 0, 0, 0, 2, -2, 0, 0, -2, -3, -4, 2, -2, -1, -1, 0, 0]
    az = BgBotAnalyzer(weights=_w13(), eval_level="1ply")
    moves = az.checker_play(board, 6, 3, cube_value=2, cube_owner="opponent", away1=2, away2=4).moves
    doubles = [az.cube_action(flip_board(m.board), cube_value=2, cube_owner="player", away1=4, away2=2).equity_dt
               for m in moves]
    assert len(moves) > 5 and min(doubles) > 1
    assert [m.equity for m in moves] == pytest.approx([-1] * len(moves), abs=2e-6)
    assert max(doubles) - min(doubles) > 0.15
    # The difference in value is tiny, so close doubles may swap places.
    assert doubles == pytest.approx(sorted(doubles), abs=0.08)


# A race, because other 3-ply searches look at fewer replies than the 2-ply one.
@pytest.mark.parametrize("board", [RACE])
def test_stage13_searches_value_a_free_double_like_the_cube_decision(board):
    cube = FREE_DOUBLES[0]
    w13 = _w13()
    one, two, three = [
        BgBotAnalyzer(weights=w13, eval_level=f"{ply}ply", parallel_threads=4) for ply in (1, 2, 3)
    ]
    holder = dict(cube, cube_owner="player", away1=cube["away2"], away2=cube["away1"])
    expected = 0.0
    for row in two.cube_action(board, incl_2ply_details=True, **cube).details["nd"]:
        after = flip_board(row["board"])
        assert row["cubeful_equity"] == pytest.approx(-one.cube_action(after, **holder).optimal_equity, abs=2e-5)
        weight = (1 if row["die1"] == row["die2"] else 2) / 36
        expected -= weight * two.cube_action(after, **holder).optimal_equity
    assert three.cube_action(board, **cube).equity_nd == pytest.approx(expected, abs=2e-5)


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply", "4ply", "truncated1", "rollout"])
@pytest.mark.parametrize("board,cube", [
    # The trailer after the Crawford game, at two scores.
    ([0, -2, 0, 0, 0, 0, 5, 0, 4, 1, 0, 0, -4, 3, 0, 0, 0, -4, 0, -4, -1, 0, 0, 0, 2, 0],
     dict(cube_value=1, cube_owner="centered", away1=3, away2=1)),
    ([0, -2, 0, 0, 0, 0, 5, 0, 4, 0, 0, 1, -4, 3, 0, 0, 0, -2, -2, -5, 0, 0, 0, 0, 2, 0],
     dict(cube_value=1, cube_owner="centered", away1=9, away2=1)),
    # Losing a 4-cube already costs the match, with neither player at match point.
    ([0, 1, 2, 3, 2, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 1, -3, -2, -4, -3, 0],
     dict(cube_value=4, cube_owner="player", away1=5, away2=3)),
])
def test_stage13_doubles_when_a_loss_already_costs_the_match(level, board, cube):
    kwargs = {"n_trials": 36} if level == "rollout" else {}
    cd = BgBotAnalyzer(weights=_w13(), eval_level=level, parallel_threads=4, **kwargs).cube_action(board, **cube)
    assert cd.equity_nd <= cd.equity_dt < cd.equity_dp
    assert cd.should_double and cd.should_take
    assert cd.optimal_equity == cd.equity_dt


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply", "4ply", "truncated1", "rollout"])
def test_stage13_can_still_be_too_good_to_double_after_crawford(level):
    # Four checkers closed out: at 2-away an undoubled gammon wins the match,
    # and a pass gives up most of it.
    board = [4, 2, 2, 2, 3, 3, 3, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0]
    kwargs = {"n_trials": 36} if level == "rollout" else {}
    az = BgBotAnalyzer(weights=_w13(), eval_level=level, parallel_threads=4, **kwargs)
    cd = az.cube_action(board, away1=2, away2=1)
    assert cd.equity_dt >= cd.equity_nd > 2.5
    assert not cd.should_double
    assert cd.optimal_equity == cd.equity_nd


@pytest.mark.parametrize("trials", [36, 100])
def test_stage13_post_move_progress_and_stratified_error(trials):
    az = BgBotAnalyzer(weights=_w13(), eval_level="rollout", truncation_depth=1,
                       n_trials=trials, parallel_threads=4)
    progress = []
    post = az.post_move_analytics(flip_board(CONTACT), cube_owner="player", cube_value=2,
                                  progress_callback=lambda n, total, _: progress.append((n, total)))
    assert progress[-1] == (trials, trials)
    if trials == 36:
        assert post.cubeful_se == 0


def test_stage13_record_paths_replay_seed_and_basis():
    w13 = _w13()

    def record(threads, basis):
        az = BgBotAnalyzer(weights=w13, eval_level="rollout", n_trials=36, parallel_threads=threads)
        az.cancel()
        with pytest.raises(RolloutCancelled):
            az.record_paths(CONTACT)
        az.reset_cancel()
        az.set_seed(113)
        progress = []
        data = az.record_paths(CONTACT, cube_value=2, cube_owner="opponent",
                               basis_cube_value=basis, progress_callback=lambda n, t: progress.append((n, t)))
        assert progress[-1] == (36, 36)
        assert progress == sorted(progress)
        assert data["seed"] == 113
        return data

    first, second = record(1, 1), record(4, 2)
    for key in ("dice", "board_after", "cube_action", "cand_board", "winner", "luck_cl"):
        np.testing.assert_array_equal(first[key], second[key])
    for key in ("raw", "luck", "value_after"):
        np.testing.assert_allclose(first[key], 2 * second[key], equal_nan=True)
    opening = first["step_offset"]
    assert abs(first["luck"][opening].sum()) < 1e-9
    assert np.abs(first["luck_cl"][opening].sum(axis=0)).max() < 1e-9


@pytest.mark.parametrize("rules", [{}, {"away1": 3, "away2": 5}])
def test_stage13_2ply_checker_play_repeats_exactly_with_threads(rules):
    """Threads share play equities, and which one computes a play first varies.

    The outcomes of a shared play were computed from a differently rounded
    encoding, so they changed from run to run.
    """
    plays = [
        ([0, 1, 3, -1, 0, -3, 6, 0, 0, -1, -1, -1, 0, 0, 3, 0, 0, 0, 0, 1, 0, 1, -2, -3, -3, 0], 2, 5),
        ([0, 3, 2, 3, -1, 0, -1, 0, 0, 0, 0, -3, 0, 0, 1, 1, 0, 0, 0, -6, 4, 0, 1, -3, -1, 0], 1, 4),
        ([0, 10, 2, 0, -1, 0, 0, 0, 0, -1, -1, 0, 0, -1, 0, 0, 0, 0, 0, -2, 0, 0, 0, -4, -5, 0], 1, 1),
        ([0, 0, 0, -1, -2, -4, 4, 0, 2, 0, 0, 0, 1, 2, 0, 0, 0, -1, 2, 0, 2, -1, -1, -5, 2, 0], 2, 2),
    ]
    analyzer = BgBotAnalyzer(eval_level="2ply", parallel_threads=8)
    for board, die1, die2 in plays:
        first = analyzer.checker_play(board, die1, die2, **rules)
        for _ in range(15):
            assert analyzer.checker_play(board, die1, die2, **rules) == first


def test_stage13_snake_2ply_uses_full_checker_set():
    one = BgBotAnalyzer(weights=_w13(), eval_level="1ply")
    two = BgBotAnalyzer(weights=_w13(), eval_level="2ply")
    details = two.cube_action(SNAKE, incl_2ply_details=True).details["nd"]
    assert len(details) == 21
    for row in details:
        plays = one.checker_play(SNAKE, row["die1"], row["die2"]).moves
        picked = next(m for m in plays if m.board == row["board"])
        assert picked.equity == pytest.approx(plays[0].equity, abs=2e-6)


def test_stage13_snake_rollout_fan_matches_checker_ranking():
    one = BgBotAnalyzer(weights=_w13(), eval_level="1ply")
    az = BgBotAnalyzer(weights=_w13(), eval_level="rollout",
                       decision_ply=1, n_trials=36, seed=42, parallel_threads=4)
    rec = az.record_paths(SNAKE)
    for i in rec["step_offset"]:
        moves = one.checker_play(SNAKE, *map(int, rec["dice"][i])).moves
        picked = next(m for m in moves if m.board == rec["board_after"][i].tolist())
        assert picked.equity == pytest.approx(moves[0].equity, abs=2e-6)
        assert rec["cand_equity"][rec["cand_offset"][i]] == pytest.approx(picked.equity, abs=2e-6)


def test_stage13_snake_search_values_selected_boards_with_cube_heads():
    post = SNAKE.copy()
    post[22] -= 1
    post[18] -= 1
    post[16] += 2
    trapped = flip_board(post)
    w13 = _w13()
    one, two, three, four = [
        BgBotAnalyzer(weights=w13, eval_level=f"{ply}ply", parallel_threads=4)
        for ply in range(1, 5)
    ]
    cd = two.cube_action(trapped, incl_2ply_details=True)
    expected = [0.0, 0.0, 0.0]
    for row in cd.details["nd"]:
        holder = flip_board(row["board"])
        weight = (1 if row["die1"] == row["die2"] else 2) / 36
        for i, az in enumerate((one, two, three)):
            value = -az.cube_action(holder).optimal_equity
            if i == 0:
                assert row["cubeful_equity"] == pytest.approx(value, abs=2e-6)
            expected[i] += weight * value
    for i, az in enumerate((two, three, four)):
        assert az.cube_action(trapped).equity_nd == pytest.approx(expected[i], abs=2e-5)
        rollout = BgBotAnalyzer(weights=w13, eval_level="rollout",
                                decision_ply=1, n_trials=36, truncation_depth=1,
                                truncation_ply=i + 1, parallel_threads=4)
        assert rollout.cube_action(trapped).equity_nd == pytest.approx(expected[i], abs=2e-5)
    _assert_valid_outcomes78(cd.outcomes_nd)
    batch = batch_cube_action([dict(board=trapped)] * 3, weights=w13,
                              eval_level="2ply", n_threads=4)
    for r in batch:
        assert r.equity_nd == pytest.approx(cd.equity_nd, abs=2e-6)
        assert r.outcomes_nd.probs78 == pytest.approx(cd.outcomes_nd.probs78, abs=2e-6)


def test_stage13_classic_backgame_horizon_resolves_cube_option():
    board = flip_board([0, 0, 0, 0, 0, 1, 2, 3, 2, 0, 0, 0, -2, 3, 0, -1, 0, 0, -2, -3, -3, -4, 2, 0, 2, 0])
    w13 = _w13()
    one = BgBotAnalyzer(weights=w13, eval_level="1ply")
    two = BgBotAnalyzer(weights=w13, eval_level="2ply")
    cd = two.cube_action(board, incl_2ply_details=True)
    for row in cd.details["nd"]:
        next_cube = one.cube_action(flip_board(row["board"]))
        assert row["cubeful_equity"] == pytest.approx(-next_cube.optimal_equity, abs=2e-6)


@pytest.mark.parametrize("reply", [False, True])
def test_stage13_backgame_fan_scores_anchor_breaks_as_contact(reply):
    w13 = _w13()
    holder = [0, 0, 1, 0, 3, 2, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -3, -2, -4, 2, -4, 2, 0]
    expected = BgBotAnalyzer(weights=w13, eval_level="1ply").checker_play(holder, 6, 4).moves[0]
    assert expected.board[22] == expected.board[24] == 2

    before = [0, -2, 2, -2, 4, 2, 4, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, -2, -2, -3, 0, -1, 0, 0]
    start = before if reply else holder
    az = BgBotAnalyzer(
        weights=w13, eval_level="rollout", decision_ply=3 if reply else 1, n_trials=36, seed=3, parallel_threads=4,
    )
    rec = az.record_paths(start)
    seen = 0
    for offset, length in zip(rec["step_offset"], rec["n_steps"], strict=True):
        if reply and (length < 2 or sorted(rec["dice"][offset]) != [4, 5]):
            continue
        step = offset + int(reply)
        if sorted(rec["dice"][step]) != [4, 6]:
            continue
        if reply:
            assert flip_board(rec["board_after"][offset].tolist()) == holder
        assert rec["board_after"][step].tolist() == expected.board
        assert rec["cand_equity"][rec["cand_offset"][step]] == pytest.approx(expected.equity, abs=2e-6)
        seen += 1
    assert seen
    corrected = rec["raw"].sum() - rec["luck"][rec["luck_valid"]].sum()
    assert az.cube_action(start).equity_nd == pytest.approx(corrected / 36, abs=2e-6)


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply", "4ply", "truncated1", "rollout"])
def test_stage13_beaver_uses_the_capped_branch(level):
    board = [0, 0, 0, 0, 0, -2, 5, 0, 5, 0, 0, 0, -3, 3, 0, 0, -2, -2, 0, -4, -2, 0, 1, 0, 1, 0]
    extra_kw = dict(n_trials=72, truncation_depth=3) if level == "rollout" else {}
    az = BgBotAnalyzer(weights=_w13(), eval_level=level, parallel_threads=4, **extra_kw)
    cd = az.cube_action(board, max_cube_value=4)
    assert cd.is_beaver
    assert cd.outcomes_dt.cube_probs == pytest.approx((0, 0, 1, 0, 0, 0), abs=1e-6)
    if level == "rollout":
        fixed = az.cube_action(board, cube_value=4, cube_owner="opponent", max_cube_value=4)
        assert cd.equity_dt == pytest.approx(4 * fixed.equity_nd)
        assert cd.equity_dt_se == pytest.approx(4 * fixed.equity_nd_se)


def _check_stage13_export(path: Path) -> None:
    # DcfnV6Header in dcfn_v6_routed.h. Re-exporting the base model
    # without refitting both race readouts can silently drop bit 7.
    with path.open("rb") as stream:
        magic, version, flags, _, races = struct.unpack("<4sIIII", stream.read(20))
    assert magic == b"DCFN" and version == 6
    assert flags & (1 << 7) and races == 2, "missing repaired race readouts"


def test_stage13_race_export(tmp_path):
    from neongammon.weights import verify_file_sha256

    model = Path(_w13().weight_paths_list[0])
    # Independent review pin. Updating the package manifest alone must not
    # bless a stale or newly exported model with the same version number.
    verify_file_sha256(model, "fa0ce1291b0aba85b82482dcdb7ad7523e540269bb37fa8e7d52c7fcb5854128")
    _check_stage13_export(model)
    stale = tmp_path / model.name
    with model.open("rb") as stream:
        header = bytearray(stream.read(20))
    header[8] &= 0x7f
    stale.write_bytes(header)
    with pytest.raises(AssertionError, match="missing repaired race readouts"):
        _check_stage13_export(stale)
    header[8] |= 0x80
    struct.pack_into("<I", header, 16, 1)
    stale.write_bytes(header)
    with pytest.raises(AssertionError, match="missing repaired race readouts"):
        _check_stage13_export(stale)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file_sha256(stale)


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply"])
@pytest.mark.parametrize("board,chances", [
    # Win, gammon, backgammon, gammon loss, backgammon loss from upstream's S11R3 at 4-ply.
    ([0, 2, 0, 2, 2, 0, 3, 0, 2, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, -3, -9, 0], (0, 0, 0, .751, 0)),
    ([0, 3, 2, 3, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -3, 0, -3, -3, -3, 0, 0], (1, .474, 0, 0, 0)),
    ([0, 1, 3, 0, -2, 0, 0, -1, -2, 0, 0, 0, -1, 0, -1, 0, 0, 0, -1, -2, -2, -2, 0, 0, -1, 0], (1, 1, .553, 0, 0)),
    ([0, 2, 0, 2, 2, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, -1, -3, 0], (0, 0, 0, 1, .700)),
])
def test_stage13_race_chances(level, board, chances):
    result = BgBotAnalyzer(eval_level=level, parallel_threads=4).cube_action(
        board, cube_value=2, cube_owner="opponent", jacoby=False)
    p = result.probs
    _assert_valid_probs5(p, result.cubeless_equity)
    assert p is not None
    got = (p.win, p.gammon_win, p.backgammon_win, p.gammon_loss, p.backgammon_loss)
    assert got == pytest.approx(chances, abs=.1)


def test_stage13_shows_no_backgammon_when_the_stragglers_always_escape():
    def chance(board):
        return BgBotAnalyzer(eval_level="1ply").cube_action(board, jacoby=False).probs.backgammon_win
    # The winner needs two more rolls, so the straggler has one: 2-1 is enough
    # from three steps away, but not from four.
    rest = [0] * 12 + [-2, -2, -2, -2, -2, -4, 0]
    assert chance([0, 5, 0, 0, -1, 0, 0] + rest) == 0
    assert chance([0, 5, 0, -1, 0, 0, 0] + rest) > 0


def test_stage13_dropped_beaver_floor_minus_two():
    # Losing bearoff race (no gammon danger, take ~ -0.95): opponent beavers and doubler drops for -2.0.
    dropped_bev_board = [0, 0, 0, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -5, -10, 0]
    az = BgBotAnalyzer(weights=_w13(), eval_level="1ply")
    cd = az.cube_action(dropped_bev_board, jacoby=True, beaver=True)
    assert cd.is_beaver
    assert cd.equity_dt == pytest.approx(-2.0, abs=1e-6)
    assert cd.outcomes_dt.loss_by_pass == pytest.approx(1.0, abs=1e-6)
    az_ro = BgBotAnalyzer(weights=_w13(), eval_level="rollout", n_trials=36, truncation_depth=3, parallel_threads=4)
    cd_ro = az_ro.cube_action(dropped_bev_board, jacoby=True, beaver=True)
    assert cd_ro.is_beaver
    assert cd_ro.equity_dt == pytest.approx(-2.0, abs=1e-6)
    assert cd_ro.equity_dt_se == pytest.approx(0.0, abs=1e-6)
    assert cd_ro.equity_double_gap_se == pytest.approx(cd_ro.equity_nd_se, abs=1e-6)

    # Too good to beaver: opponent wins >2.0 on plain take, so they decline to beaver.
    cd_too_good = az.cube_action(flip_board(RACE), jacoby=True, beaver=True)
    assert not cd_too_good.is_beaver
    assert cd_too_good.equity_dt < -2.0


@pytest.mark.parametrize("checker,cube", [(1, 1), (2, 2), (1, 3), (3, 3)])
def test_stage13_simulator_reconstructs_no_double(checker, cube):
    az = BgBotAnalyzer(weights=_w13(), eval_level="rollout", n_trials=36, parallel_threads=4,
                       checker=TrialEvalConfig(ply=checker), cube=TrialEvalConfig(ply=cube))
    rec = az.record_paths(CONTACT)
    vr = rec["raw"].sum() - rec["luck"][rec["luck_valid"]].sum()
    assert vr / 36 == pytest.approx(az.cube_action(CONTACT).equity_nd, abs=2e-6)
    assert set(rec["end_kind"]) == {1, 2}
    assert not rec["luck_valid"][rec["step_offset"]].any()


_CAPPED_BEAVER = [0, 0, 0, 0, 3, 3, 3] + [0] * 14 + [-4, -3, -2, 0, 0]


def _full(**kw) -> BgBotAnalyzer:
    return BgBotAnalyzer(weights=_w13(), eval_level="rollout", truncation_depth=5,
                         parallel_threads=4, seed=42, **kw)


def _cube_values(r) -> list[float]:
    return [r.equity_nd, r.equity_dt, r.equity_nd_se, r.equity_dt_se, r.equity_double_gap_se or 0.0,
            r.probs.win, *r.outcomes_nd.probs78, *r.outcomes_dt.probs78]


@pytest.mark.parametrize("board,cube", [
    (CONTACT, {}),
    (CONTACT, dict(away1=3, away2=5)),
    (CONTACT, dict(cube_value=2, cube_owner="opponent")),
    (_CAPPED_BEAVER, dict(max_cube_value=4)),
])
def test_stage13_batches_equal_one_long_rollout(board, cube):
    batched = _full(n_trials=36, target_se=1e-9, max_batches=4).cube_action(board, **cube)
    fixed = _full(n_trials=144).cube_action(board, **cube)
    assert _cube_values(batched) == pytest.approx(_cube_values(fixed), abs=1e-6)
    assert batched.optimal_action == fixed.optimal_action


def test_stage13_target_se_stops_once_both_errors_reach_it():
    one = _full(n_trials=36).cube_action(CONTACT)
    assert one.equity_dt_se > 0.02
    reports = []
    r = _full(n_trials=36, target_se=0.02).cube_action(
        CONTACT, progress_callback=lambda done, total, _: reports.append((done, total)))
    assert 0 < r.equity_nd_se <= 0.02 and 0 < r.equity_dt_se <= 0.02
    done, total = reports[-1]
    assert done == total and total > 36 and total % 36 == 0
    # One batch fewer had not reached the target yet.
    before = _full(n_trials=total - 36).cube_action(CONTACT)
    assert max(before.equity_nd_se, before.equity_dt_se) > 0.02
    # A loose target stops after the first batch.
    assert _cube_values(_full(n_trials=36, target_se=1.0).cube_action(CONTACT)) == _cube_values(one)


def test_stage13_target_se_with_partial_blocks_and_single_trials():
    reports = []
    r = _full(n_trials=37, target_se=1e-9, max_batches=3).cube_action(
        CONTACT, progress_callback=lambda done, total, _: reports.append((done, total)))
    assert reports[-1] == (111, 111)
    assert 0 < r.equity_nd_se < 1
    # A single trial has no error estimate and must not count as converged.
    assert _full(n_trials=1, target_se=0.5, max_batches=2).cube_action(CONTACT).equity_nd_se > 0


def test_stage13_checker_play_and_post_move_honor_target_se():
    batched = _full(n_trials=36, target_se=1e-9, max_batches=3)
    fixed = _full(n_trials=108)
    a, b = batched.checker_play(CONTACT, 3, 1).moves, fixed.checker_play(CONTACT, 3, 1).moves
    assert [m.board for m in a] == [m.board for m in b]
    assert [m.equity for m in a] == pytest.approx([m.equity for m in b], abs=1e-6)
    assert [m.std_error or 0 for m in a] == pytest.approx([m.std_error or 0 for m in b], abs=1e-6)
    pa, pb = batched.post_move_analytics(CONTACT), fixed.post_move_analytics(CONTACT)
    assert (pa.cubeful_equity, pa.cubeful_se) == pytest.approx((pb.cubeful_equity, pb.cubeful_se), abs=1e-6)


def test_stage13_cancel_in_a_later_batch():
    az = _full(n_trials=36, target_se=1e-9, max_batches=1000)
    with pytest.raises(RolloutCancelled):
        az.cube_action(CONTACT, progress_callback=lambda done, total, _: az.cancel() if done > 40 else None)
    az.reset_cancel()
    assert az._direct_analyzer is not None


@pytest.mark.parametrize("kw", [
    dict(target_se=-0.1), dict(target_se=float("nan")), dict(target_se=float("inf")),
    dict(target_se=0.1, max_batches=0), dict(target_se=0.1, max_batches=1.5), dict(prefilter_threshold=0.1),
])
def test_stage13_rejects_bad_rollout_settings(kw):
    with pytest.raises(ValueError, match=next(reversed(kw))):
        _full(**kw)


@pytest.mark.parametrize("kw", [
    dict(ultra_late_threshold=2), dict(ultra_late_threshold=199),
    dict(cubeful_late_threshold=2), dict(cubeful_late_threshold=-1), dict(cubeful_trial_moves=False),
])
def test_stage13_rejects_trial_policies_it_does_not_have(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        _full(**kw)


def test_stage13_accepts_values_that_ask_for_what_it_does():
    kw = dict(ultra_late_threshold=9999, cubeful_late_threshold=0, cubeful_trial_moves=True)
    explicit = _full(n_trials=36, **kw).cube_action(CONTACT)
    assert _cube_values(explicit) == _cube_values(_full(n_trials=36).cube_action(CONTACT))
    _full(ultra_late_threshold=200, cubeful_late_threshold=200)


def test_stage13_truncated_presets_reject_cubeless_trial_moves():
    # These two are not in the fixed-preset check, so they reach the Stage 13 one.
    for kw in (dict(cubeful_trial_moves=False), dict(cubeful_late_threshold=2)):
        with pytest.raises(ValueError, match=next(iter(kw))):
            BgBotAnalyzer(weights=_w13(), eval_level="truncated2", **kw)


@pytest.mark.parametrize("level", ["truncated2", "truncated3"])
def test_aggregate_xg_pr_overrides_start_from_the_preset(level, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import aggregate_xg_pr as agg

    preset = BgBotAnalyzer(eval_level=level).cube_action(CONTACT)
    monkeypatch.setattr(agg, "_re_eval_analyzer", None)
    monkeypatch.setattr(agg, "_RE_EVAL_LEVEL", level)
    monkeypatch.setattr(agg, "_RE_EVAL_TRUNC_DEPTH", (7, 21) if level == "truncated3" else 7)  # the presets' own
    custom = agg._get_re_eval_analyzer()
    assert custom._eval_level == "rollout"
    assert _cube_values(custom.cube_action(CONTACT)) == pytest.approx(_cube_values(preset), abs=1e-6)
    # Both roll out as many candidate moves: the preset's six within 0.10.
    direct = BgBotAnalyzer(eval_level=level)._direct_analyzer
    limits = ("_filter_max_moves", "_filter_threshold")
    assert [getattr(custom._direct_analyzer, n) for n in limits] == [getattr(direct, n) for n in limits]


def test_aggregate_xg_pr_rolls_out_a_move_the_filter_dropped(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import aggregate_xg_pr as agg

    analyzer = BgBotAnalyzer(eval_level="truncated1")
    monkeypatch.setattr(agg, "_re_eval_analyzer", analyzer)
    moves = [{"board": m.board, "equity": m.equity, "eval_level": m.eval_level}
             for m in analyzer.checker_play(CONTACT, 6, 2).moves]
    rolled, dropped = moves[0], moves[-1]
    assert (rolled["eval_level"], dropped["eval_level"]) == ("Rollout", "1-ply")
    # The equity is on the same scale as the moves checker_play rolls out itself.
    assert agg._evaluate_single_board_at_re_eval(
        analyzer, rolled["board"], 1, "centered") == pytest.approx(rolled["equity"], abs=1e-6)
    entry, updated = agg._ensure_boards_at_re_eval({"moves": moves}, [dropped["board"]], 1, "centered", 0)
    assert updated
    assert {m["eval_level"] for m in entry["moves"] if m["board"] == dropped["board"]} == {"Rollout"}


def test_stage13_truncated_presets_reject_prefilter_threshold():
    for level in ("truncated2", "truncated3"):
        with pytest.raises(ValueError, match="prefilter_threshold"):
            BgBotAnalyzer(weights=_w13(), eval_level=level, prefilter_threshold=0.2)


@pytest.fixture(scope="module")
def owner_paths() -> dict:
    """Calls that pass a cube owner to DirectCubefulAnalyzer and its engine."""
    one = DirectCubefulAnalyzer(eval_level="1ply")
    eng = one.engine
    two = DirectCubefulAnalyzer(eval_level="2ply", engine=eng)
    ro = DirectCubefulAnalyzer(eval_level="rollout", n_trials=36, truncation_depth=2, engine=eng)
    def row(o):
        return dict(board=CONTACT, cube_value=2, cube_owner=o)

    def play(o):
        return dict(row(o), die1=3, die2=1)

    paths = {"1ply choose": lambda o: one.choose_move(CONTACT, 3, 1, 2, o)}
    for name, az in (("1ply", one), ("2ply", two), ("rollout", ro)):
        paths[f"{name} cube"] = lambda o, az=az: az.cube_action(CONTACT, 2, o).equity_nd
        paths[f"{name} checker"] = lambda o, az=az: az.checker_play(CONTACT, 3, 1, 2, o)[0].equity
        paths[f"{name} post-move"] = lambda o, az=az: az.post_move_analytics(CONTACT, o, 2).cubeful_equity
    paths["2ply details"] = lambda o: two.cube_action(CONTACT, 2, o, incl_2ply_details=True).equity_nd
    ctx = (0, 0, False, True, True, 0)
    paths.update({
        "raw choose_move_1ply": lambda o: eng.choose_move_1ply(CONTACT, 3, 1, 2, o, True, True, 0),
        "raw cube_action": lambda o: eng.cube_action(CONTACT, 2, o).equity_nd,
        "raw cube_action_fast": lambda o: eng.cube_action_fast(CONTACT, 2, o, *ctx, 1, 1, 0)[0],
        "raw checker_play": lambda o: eng.checker_play(CONTACT, 3, 1, 2, o)[0].equity,
        "raw checker_play_fast": lambda o: eng.checker_play_fast(
            CONTACT, 3, 1, 2, o, *ctx, 1, 5, 0.08, None, 1, 0)[0][0][1],
        "raw record_paths": lambda o: eng.record_paths(
            CONTACT, 2, o, *ctx, 2, 36, 42, 1, 1, 1, 20, 1, 1, 1)["final_owner"].tolist(),
        "raw batch_cube_action": lambda o: eng.batch_cube_action([row(o)], n_plies=1)[0].equity_nd,
        "raw batch_checker_play": lambda o: eng.batch_checker_play([play(o)], n_plies=1)[0][0].equity,
        "raw batch_rollout_cube": lambda o: eng.batch_rollout_cube([row(o)], level_code=1)[0].equity_nd,
        "raw batch_rollout_checker": lambda o: eng.batch_rollout_checker([play(o)], level_code=1)[0][0].equity,
    })
    return paths


_OWNER_PATHS = (
    "1ply choose", "1ply cube", "1ply checker", "1ply post-move", "2ply cube", "2ply checker", "2ply post-move",
    "2ply details", "rollout cube", "rollout checker", "rollout post-move", "raw choose_move_1ply",
    "raw cube_action", "raw cube_action_fast", "raw checker_play", "raw checker_play_fast", "raw record_paths",
    "raw batch_cube_action", "raw batch_checker_play", "raw batch_rollout_cube", "raw batch_rollout_checker",
)


def test_direct_cube_owner_paths_are_all_listed(owner_paths):
    assert set(owner_paths) == set(_OWNER_PATHS)


@pytest.mark.parametrize("path", _OWNER_PATHS)
def test_direct_cube_owner_is_validated_on_every_path(owner_paths, path):
    call = owner_paths[path]
    for bad in ("pizza", "xyz", "", "p", "o", "center", "player ", "pl\udc80yer", "ｐlayer",
                3, -1, 2**80, True, 1.0, None, b"player", bgbot_cpp.CubeOwner(7)):
        with pytest.raises(ValueError, match="Invalid cube owner.*centered, player, or opponent"):
            call(bad)
    owners = bgbot_cpp.CubeOwner
    for code, (name, native) in enumerate((
        ("centered", owners.CENTERED), ("player", owners.PLAYER), ("opponent", owners.OPPONENT),
    )):
        expected = call(name)
        for same in (name.upper(), name.title(), native, code):
            assert call(same) == expected, same


def test_direct_cube_owner_changes_the_result(owner_paths):
    # Guards the equality checks above: the three owners must not evaluate alike.
    for path in _OWNER_PATHS:
        if "choose" not in path:
            values = [owner_paths[path](o) for o in ("centered", "player", "opponent")]
            assert len({str(v) for v in values}) == 3, path


def _results(level: str) -> dict:
    """One result of every kind, from fresh analyzers and engines.

    One thread, because threaded N-ply results can differ in the last digits.
    """
    kw = dict(n_trials=36, truncation_depth=2) if level == "rollout" else {}
    out = {}
    for name, cls in (("facade", BgBotAnalyzer), ("direct", DirectCubefulAnalyzer)):
        az = cls(eval_level=level, parallel_threads=1, **kw)
        play = az.checker_play(CONTACT, 3, 1)
        out[f"{name} checker"] = play
        out[f"{name} move"] = (play if isinstance(play, list) else play.moves)[1]
        out[f"{name} outcomes"] = out[f"{name} move"].outcomes
        out[f"{name} cube"] = az.cube_action(CONTACT)
        out[f"{name} match cube"] = az.cube_action(CONTACT, away1=3, away2=5)
        out[f"{name} post-move"] = az.post_move_analytics(CONTACT)
    if level != "rollout":
        out["batch cube"] = batch_cube_action_nply([dict(board=CONTACT)], eval_level=level, n_threads=1)[0]
        out["batch checker"] = batch_checker_play(
            [dict(board=CONTACT, die1=3, die2=1)], eval_level=level, n_threads=1)[0]
    if level == "1ply":
        out["batch eval"] = batch_evaluate([dict(board=CONTACT)])[0]
        out["batch post-move"] = batch_post_move_evaluate([dict(board=CONTACT)])[0]
    return out


@pytest.mark.parametrize("level", ["1ply", "2ply", "rollout"])
def test_stage13_results_behave_like_plain_dataclasses(level):
    # The second set stays unread until each check, so both lazy and read results are covered.
    first, second = _results(level), _results(level)
    for name, a in first.items():
        b = second[name]
        text = repr(a)
        assert "_Fast" not in text and "_Lazy" not in text and "<locals>" not in text, name
        assert text == repr(copy.copy(b)), name
        assert a == b and not a != b, name
        for source in (a, second[name]):
            for clone in (pickle.loads(pickle.dumps(source)), copy.deepcopy(source)):
                assert clone == source and source == clone, name
                assert repr(clone) == text, name
        if not isinstance(a, list):
            changed = fields(a)[0].name
            c = replace(a, **{changed: "changed"})
            assert getattr(c, changed) == "changed" and c != a, name
            assert {**asdict(c), changed: None} == {**asdict(a), changed: None}, name


def test_stage13_batch_results_compute_outcomes_on_first_read():
    row = dict(board=CONTACT, die1=3, die2=1)
    results = (
        batch_checker_play([row])[0].moves[1], batch_post_move_evaluate([row])[0],
        *batch_evaluate([row]), *batch_cube_action([row]), *batch_cube_action_nply([row], eval_level="1ply"),
    )
    for result in results:
        names = [f.name for f in fields(result) if f.name.startswith("outcomes")]
        for outcomes in [getattr(result, name) for name in names]:
            assert "win" not in vars(outcomes)
            assert outcomes.win + outcomes.loss == pytest.approx(1.0, abs=1e-5)
            assert "win" in vars(outcomes)
            assert outcomes.flip_perspective().win == outcomes.loss
            assert outcomes.flip_perspective().flip_perspective() == outcomes


def test_stage13_batch_moves_can_be_changed():
    move, other = batch_checker_play([dict(board=CONTACT, die1=3, die2=1)])[0].moves[:2]
    assert type(pickle.loads(pickle.dumps(move))) is MoveAnalysis
    probs, outcomes = other.probs, other.outcomes
    move.probs, move.outcomes, move.std_error = probs, outcomes, 0.5
    assert move.probs is probs and move.outcomes is outcomes and move.std_error == 0.5
    assert other.std_error is None


def test_stage13_pickled_results_are_the_public_types():
    az = BgBotAnalyzer(eval_level="2ply")
    cube, move = az.cube_action(CONTACT), az.checker_play(CONTACT, 3, 1).moves[0]
    for result, public in ((cube, CubeActionResult), (move, MoveAnalysis), (move.outcomes, IntuitiveCubefulAnalytics)):
        assert isinstance(result, public)
        assert type(pickle.loads(pickle.dumps(result))) is public
        assert type(replace(result)) is public


@pytest.mark.parametrize("level", ["1ply", "2ply"])
def test_stage13_scalar_and_batch_results_compare_equal(level):
    # One thread, because threaded N-ply results can differ in the last digits.
    az = BgBotAnalyzer(eval_level=level, parallel_threads=1)
    assert az.checker_play(CONTACT, 3, 1) == batch_checker_play(
        [dict(board=CONTACT, die1=3, die2=1)], eval_level=level, n_threads=1)[0]
    assert az.cube_action(CONTACT) == batch_cube_action_nply(
        [dict(board=CONTACT)], eval_level=level, n_threads=1)[0]


def test_stage13_outcomes_compare_by_value():
    out = BgBotAnalyzer(eval_level="1ply").cube_action(CONTACT).outcomes_nd
    raw = DirectCubefulAnalyzer(eval_level="1ply").engine.cube_action(CONTACT).outcomes_nd
    from_cpp = IntuitiveCubefulAnalytics.from_cpp(raw)
    from_array = _lazy_probs78(
        np.asarray([raw.probs78], dtype=np.float32), 0, raw.start_cube, raw.start_owner)
    eager = IntuitiveCubefulAnalytics._eager_from_cpp(raw)
    twice = out.flip_perspective().flip_perspective()
    kinds = [out, from_cpp, from_array, eager, twice]
    assert all(a == b for a in kinds for b in kinds)
    assert out != out.flip_perspective() and eager != "outcomes"


def test_stage13_outcomes_first_read_from_many_threads():
    az = BgBotAnalyzer(eval_level="1ply")
    expected = az.cube_action(CONTACT).outcomes_nd.win
    with ThreadPoolExecutor(8) as pool:
        for _ in range(100):
            lazy = az.cube_action(CONTACT).outcomes_nd
            assert set(pool.map(lambda _, o=lazy: o.win, range(16))) == {expected}


def _cube_in_worker(level: str):
    return BgBotAnalyzer(eval_level=level, parallel_threads=1).cube_action(CONTACT)


def test_stage13_results_cross_a_process_pool():
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        assert pool.submit(_cube_in_worker, "1ply").result() == _cube_in_worker("1ply")


@pytest.fixture
def weights_copy(tmp_path):
    source = resolve_direct_weights()
    return shutil.copyfile(source, tmp_path / "copy.dcfn")


def _overwrite(path, data: bytes) -> None:
    """Change the contents but keep the size and modification time."""
    before = os.stat(path)
    assert len(data) == before.st_size
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_stage13_engines_share_loaded_weights(weights_copy):
    path = str(weights_copy)
    first = bgbot_cpp.DirectCubefulEngine(path)
    expected = first.cube_action(CONTACT).equity_nd
    _overwrite(weights_copy, bytes(weights_copy.stat().st_size))
    # The file is unreadable now, so this engine can only work from the shared weights.
    second = bgbot_cpp.DirectCubefulEngine(path)
    del first
    assert second.cube_action(CONTACT).equity_nd == expected
    third = bgbot_cpp.DirectCubefulEngine(path)
    del second, third
    with pytest.raises(RuntimeError, match="Invalid DCFN magic"):
        bgbot_cpp.DirectCubefulEngine(path)


def test_stage13_replaced_weights_file_is_read_again(weights_copy):
    path = str(weights_copy)
    engine = bgbot_cpp.DirectCubefulEngine(path)
    expected = engine.cube_action(CONTACT).equity_nd
    weights_copy.write_bytes(b"not a model")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Invalid DCFN magic"):
            bgbot_cpp.DirectCubefulEngine(path)
    with pytest.raises(RuntimeError, match="Invalid DCFN magic"):
        engine.load(path)
    assert engine.cube_action(CONTACT).equity_nd == expected
    weights_copy.unlink()
    with pytest.raises(RuntimeError, match="Cannot open DCFN file"):
        bgbot_cpp.DirectCubefulEngine(path)


def test_stage13_analyzers_sharing_weights_keep_their_own_state():
    kw = dict(eval_level="rollout", n_trials=36, truncation_depth=2, parallel_threads=1)
    a, b = DirectCubefulAnalyzer(**kw), DirectCubefulAnalyzer(**kw)
    expected = b.cube_action(CONTACT)
    a.engine.set_bifurcation_policy(0)
    assert b.engine.bifurcation_policy() == 1
    a.cancel()
    with pytest.raises(bgbot_cpp.RolloutCancelled):
        a.cube_action(CONTACT)
    assert b.cube_action(CONTACT) == expected


def test_stage13_engines_created_from_many_threads(weights_copy):
    with ThreadPoolExecutor(8) as pool:
        engines = list(pool.map(lambda _: bgbot_cpp.DirectCubefulEngine(str(weights_copy)), range(16)))
        assert len(set(pool.map(lambda e: e.cube_action(CONTACT).equity_nd, engines))) == 1


@pytest.fixture(scope="module")
def packs():
    """The engine and the packs of a cube decision and two checker plays (lazy and N-ply)."""
    az = BgBotAnalyzer(eval_level="1ply")
    engine = az._direct_analyzer.engine
    cube, lazy = az.cube_action(CONTACT), az.checker_play(CONTACT, 3, 1)
    nply = BgBotAnalyzer(eval_level="2ply").checker_play(CONTACT, 3, 1)
    assert cube._pack[0] == lazy.moves[0]._pack[0] == 1 and nply.moves[0]._pack[0] == 0
    return engine, cube._pack, lazy.moves[0]._pack, nply.moves[0]._pack, len(lazy.moves)


def test_stage13_move_packs_reject_bad_input(packs):
    engine, cube, lazy, nply, n = packs
    probs5, outcome = engine.unpack_v6_move_probs5, engine.materialize_v6_move_outcome
    assert len(probs5(lazy, n - 1)) == len(probs5(nply, n - 1)) == 5
    assert len(outcome(lazy, n - 1)[0]) == 78 * 4
    huge = b"\xff" * 4
    for read, good in ((probs5, lazy), (probs5, nply), (outcome, lazy)):
        for idx in (-1, n, 10**6, 2**31 - 1, -(2**31)):
            with pytest.raises(ValueError, match="out of range"):
                read(good, idx)
        for bad in (b"", good[:1], good[:4], good[:-1], good + b"\0", good[:4] + huge + good[8:]):
            with pytest.raises(ValueError, match="pack"):
                read(bad, 0)
        with pytest.raises(ValueError, match="Unknown move pack mode"):
            read(b"\x02" + good[1:], 0)
    for other in (nply, cube):
        with pytest.raises(ValueError, match="pack"):
            outcome(other, 0)


def test_stage13_cube_packs_reject_bad_input(packs):
    engine, cube, lazy, nply, _ = packs
    read = engine.materialize_v6_cube_outcomes
    assert len(read(cube)[0]) == 3 * 78 * 4
    corrupt = [cube[:1] + bytes([fill]) * (len(cube) - 1) for fill in (0x7F, 0xFF)]
    for bad in (b"", cube[:-1], cube + b"\0", b"\0" + cube[1:], lazy, nply, *corrupt):
        with pytest.raises(ValueError, match="pack"):
            read(bad)


def test_stage13_engine_rejects_board_values_beyond_int32():
    engine = DirectCubefulAnalyzer(eval_level="1ply").engine
    for value in (2**32 + 1, -(2**31) - 1):
        with pytest.raises(ValueError, match="out of range"):
            engine.cube_action([0, value] + [0] * 24)


# Fails the k-th allocation Python makes after fail_at(k).
_FAILING_ALLOCATOR = """
#include <stddef.h>
typedef struct {
    void *ctx;
    void *(*malloc)(void *, size_t);
    void *(*calloc)(void *, size_t, size_t);
    void *(*realloc)(void *, void *, size_t);
    void (*free)(void *, void *);
} Allocator;
extern void PyMem_GetAllocator(int, Allocator *);
extern void PyMem_SetAllocator(int, Allocator *);
static Allocator real[3];
static long left = -1;
static int fail(void) { return left >= 0 && left-- == 0; }
static void *m(void *a, size_t n) { return fail() ? 0 : ((Allocator *)a)->malloc(((Allocator *)a)->ctx, n); }
static void *c(void *a, size_t k, size_t n) { return fail() ? 0 : ((Allocator *)a)->calloc(((Allocator *)a)->ctx, k, n); }
static void *r(void *a, void *p, size_t n) { return fail() ? 0 : ((Allocator *)a)->realloc(((Allocator *)a)->ctx, p, n); }
static void f(void *a, void *p) { ((Allocator *)a)->free(((Allocator *)a)->ctx, p); }
void install(void) {
    for (int domain = 0; domain < 3; ++domain) {
        PyMem_GetAllocator(domain, &real[domain]);
        Allocator hook = {&real[domain], m, c, r, f};
        PyMem_SetAllocator(domain, &hook);
    }
}
void fail_at(long k) { left = k; }
"""

# Runs in its own process, because a missing check would crash the interpreter.
_FAILED_ALLOCATIONS = """
import ctypes, sys
from neongammon import BgBotAnalyzer, CheckerPlayResult

allocator = ctypes.PyDLL(sys.argv[1])
allocator.install.restype = allocator.fail_at.restype = None
allocator.fail_at.argtypes = [ctypes.c_long]
board = {board}
az = BgBotAnalyzer(eval_level="1ply")
engine = az._direct_analyzer.engine
rules = (1, "centered", 0, 0, False, True, True, 0, 1)
calls = [
    lambda: engine.bgbot_cube_action_fast(board, *rules, 1, "1-ply", az._fast_cube_cls),
    lambda: engine.bgbot_checker_play_fast(
        tuple(board), 3, 1, *rules, 5, 0.08, None, 1, "1-ply", CheckerPlayResult, az._fast_move_cls),
    lambda: engine.cube_action_fast(board, *rules, 1),
    lambda: engine.checker_play_fast(board, 3, 1, *rules, 5, 0.08, None, 1),
]
allocator.install()
for call in calls:
    call()
    failed = 0
    for k in range(300):
        try:
            allocator.fail_at(k)
            call()
        except (MemoryError, RuntimeError):
            failed += 1
        try:
            allocator.fail_at(-1)
        except ctypes.ArgumentError:
            pass  # The failure hit this call instead, and there is only one.
    print(failed)
"""


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_stage13_fast_paths_survive_failed_allocations(tmp_path):
    source, library = tmp_path / "failing.c", tmp_path / "failing.dylib"
    source.write_text(_FAILING_ALLOCATOR)
    subprocess.run(["cc", "-shared", "-undefined", "dynamic_lookup", str(source), "-o", str(library)], check=True)
    run = subprocess.run([sys.executable, "-c", _FAILED_ALLOCATIONS.format(board=CONTACT), str(library)],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, (run.returncode, run.stderr[-2000:])
    cube, checker, raw_cube, raw_checker = map(int, run.stdout.split())
    assert min(cube, raw_cube) >= 1 and min(checker, raw_checker) >= 50


_LEVEL_SPELLINGS = [
    (name, level)
    for level, names in {
        "1ply": ("1p", "1P", "1PLY", " 1ply "), "2ply": ("2p", "2P"), "3ply": ("3p",), "4ply": ("4p",),
        "truncated1": ("1t", "1T", "Truncated1"), "truncated2": ("2t",), "truncated3": ("3t",),
        "rollout": ("r", "R", "ROLLOUT"),
    }.items()
    for name in (level, *names)
]


@pytest.mark.parametrize("model", ["stage13", "stage11r"])
@pytest.mark.parametrize(("name", "level"), _LEVEL_SPELLINGS)
def test_level_aliases_act_like_the_full_name(model, name, level):
    weights = WeightConfig.from_model(model)

    def outcome(spelling, **options):
        try:
            return BgBotAnalyzer(weights, spelling, **options)._eval_level
        except ValueError as error:
            return str(error)

    assert BgBotAnalyzer(weights, name)._eval_level == level
    for options in ({"n_trials": 36}, {"target_se": 0.01}, {"filter_max_moves": 3}, {"prefilter_threshold": 0.1}):
        assert outcome(name, **options) == outcome(level, **options), options
    if level != "rollout":
        assert "does not accept" in outcome(name, n_trials=36)


def test_level_aliases_share_the_cached_engine_and_give_equal_results():
    for name, level in (("2p", "2ply"), ("3P", "3ply")):
        a, b = (BgBotAnalyzer(eval_level=n, parallel_threads=1) for n in (name, level))
        assert a._direct_analyzer.engine is b._direct_analyzer.engine
        assert a.cube_action(CONTACT) == b.cube_action(CONTACT)
    kw = dict(n_trials=36, truncation_depth=2, decision_ply=1, truncation_ply=2, parallel_threads=1)
    for cls in (BgBotAnalyzer, DirectCubefulAnalyzer):
        assert cls(eval_level="R", **kw).cube_action(CONTACT) == cls(eval_level="rollout", **kw).cube_action(CONTACT)


@pytest.mark.parametrize("level", ["", "5ply", "2-ply", "truncated4", "t", None, 2])
def test_unknown_levels_raise_value_error(level):
    for make in (BgBotAnalyzer, DirectCubefulAnalyzer, lambda eval_level: BgBotAnalyzer(
            WeightConfig.from_model("stage11r"), eval_level)):
        with pytest.raises(ValueError, match="Unsupported eval_level"):
            make(eval_level=level)


@pytest.mark.parametrize("board, dice, cube_value, cube_owner, best", [
    ([0, 0, 0, 1, 4, -2, 4, 2, 2, 2, 0, -1, 0, 0, 0, 0, 0, -1, 0, -3, -2, -2, -3, -1, 0, 0], (3, 4), 2, "opponent",
     [0, 1, 1, 1, 3, -2, 3, 2, 2, 2, 0, -1, 0, 0, 0, 0, 0, -1, 0, -3, -2, -2, -3, -1, 0, 0]),
    ([0, 1, 1, 1, 4, -2, 3, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -3, -2, -2, -2, -2, 0, 0], (2, 4), 2, "opponent",
     [0, 1, 2, 1, 4, -2, 3, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -3, -2, -2, -2, -2, 0, 0]),
    ([1, 3, 4, 2, 2, 2, 0, 0, 0, 0, 0, 0, -1, 0, 0, -1, -1, 0, 0, -3, -2, 0, -3, -3, 0, 0], (3, 1), 4, "opponent",
     [1, 3, 5, 0, 2, 2, 0, 0, 0, 0, 0, 0, -1, 0, 0, -1, -1, 0, 0, -3, -2, 0, -3, -3, 0, 0]),
    ([0, -1, 0, 2, 2, 3, 3, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, -3, -2, -3, -2, 2, -2, -2, 0, 0], (1, 4), 1, "centered",
     [0, -1, 0, 2, 3, 3, 3, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, -3, -2, -3, -2, 2, -2, -2, 0, 0]),
])
def test_three_ply_search_keeps_the_good_replies(board, dice, cube_value, cube_owner, best):
    # Both benchmark referees put these moves first. With only 4 replies kept
    # per roll, 3-ply chose moves that lose 0.023 to 0.032.
    moves = BgBotAnalyzer(eval_level="3ply", parallel_threads=1).checker_play(
        board, *dice, cube_value=cube_value, cube_owner=cube_owner).moves
    assert moves[0].board == best


def test_three_ply_truncated_rollout_averages_a_short_and_a_long_trial():
    settings = dict(eval_level="rollout", n_trials=360, decision_ply=3, late_ply=2, late_threshold=2,
                    truncation_ply=3, parallel_threads=4)
    # Full rollouts put double/take at 0.68 and no double at 0.84. Trials of 7 half-moves alone double.
    board = [0, -2, 2, -3, 2, 3, 3, 2, 0, 0, 2, 1, 0, 0, 0, 0, 0, -1, 0, -1, -3, -2, -2, -1, 0, 0]

    def run(**kw):
        return BgBotAnalyzer(**kw).cube_action(board, away1=3, away2=4)

    preset, short, long = run(eval_level="truncated3", parallel_threads=4), run(**settings, truncation_depth=7), run(
        **settings, truncation_depth=21)
    assert short.should_double and not preset.should_double
    for field in ("equity_nd", "equity_dt", "cubeless_equity"):
        mean = (getattr(short, field) + getattr(long, field)) / 2
        assert getattr(preset, field) == pytest.approx(mean, abs=1e-4)
    assert _cube_values(run(**settings, truncation_depth=(7, 21))) == _cube_values(preset)


@pytest.mark.parametrize("stops", [(21, 7), (1, 7), (0, 7), (7, 7), (7,), (7, 14, 21)])
def test_two_truncation_depths_must_rise(stops):
    with pytest.raises(ValueError, match="truncation_depth"):
        BgBotAnalyzer(eval_level="rollout", truncation_depth=stops)


def test_two_truncation_depths_need_stage13():
    with pytest.raises(TypeError, match="stage13"):
        BgBotAnalyzer(weights=WeightConfig.from_model("stage11r"), eval_level="rollout", truncation_depth=(7, 21))


@pytest.mark.parametrize("board, dice, context, best", [
    ([2, 0, 2, 2, 2, 2, 2, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, -2, -2, -3, -2, -2, -2, 1, 0, 0], (6, 1),
     dict(cube_value=2, cube_owner="player", away1=5, away2=5),
     [2, 1, 1, 2, 2, 2, 2, 2, 0, 1, 0, 0, 0, 0, 0, 0, 1, -2, -2, -3, -2, -2, -2, 1, 0, 0]),
    ([1, 0, 0, 1, 3, 2, 2, -2, 2, 0, 0, 0, -4, 2, 2, 0, 0, 1, 0, -3, -1, 0, 0, -2, -2, 0], (4, 1),
     dict(away1=2, away2=5),
     [1, 0, 0, 2, 2, 2, 2, -2, 2, 1, 0, 0, -4, 1, 2, 0, 0, 1, 0, -3, -1, 0, 0, -2, -2, 0]),
])
def test_truncated_rollouts_screen_moves_at_three_plies(board, dice, context, best):
    # A 2-ply screen put these moves 0.12 and 0.15 behind and never rolled them
    # out. Both benchmark referees prefer them, by at least 0.06 and 0.02.
    moves = BgBotAnalyzer(eval_level="truncated2").checker_play(board, *dice, **context).moves
    assert next(m.eval_level for m in moves if m.board == best) == "Rollout"
