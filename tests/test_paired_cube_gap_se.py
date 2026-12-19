# SPDX-License-Identifier: MPL-2.0
"""Tests for paired cube rollout gap standard error (equity_double_gap_se)."""
from __future__ import annotations

import math

import pytest

from neongammon import BgBotAnalyzer, STARTING_BOARD

# Moderately advantageous contact position where ND and DT move strongly together.
ADVANTAGE_CONTACT = [
    0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -4, 4, 0, 0, 0, -3, 0, -5, 0, 0, 0, 1, 2, 0,
]

# Money position where opponent beavers and original doubler takes (-1 < DT < 0).
BEAVER_BOARD = [0] * 26
BEAVER_BOARD[1] = 4
BEAVER_BOARD[4] = 4
BEAVER_BOARD[5] = 4
BEAVER_BOARD[6] = 3
BEAVER_BOARD[24] = -4
BEAVER_BOARD[23] = -4
BEAVER_BOARD[21] = -4
BEAVER_BOARD[20] = -3

# Losing race where opponent beavers and original doubler drops at -2.0.
DROPPED_BEAVER_BOARD = [0] * 26
DROPPED_BEAVER_BOARD[4] = 1
DROPPED_BEAVER_BOARD[5] = 2
DROPPED_BEAVER_BOARD[6] = 2
DROPPED_BEAVER_BOARD[23] = -2
DROPPED_BEAVER_BOARD[24] = -3


def test_non_rollout_cube_action_leaves_double_gap_se_none():
    a = BgBotAnalyzer(eval_level="1ply", parallel_threads=1)
    r = a.cube_action(STARTING_BOARD)
    assert r.equity_double_gap_se is None


def test_money_rollout_double_gap_se_tighter_than_unpaired():
    a = BgBotAnalyzer(
        eval_level="rollout",
        n_trials=72,
        truncation_depth=5,
        decision_ply=1,
        parallel_threads=1,
        seed=42,
    )
    r = a.cube_action(ADVANTAGE_CONTACT, beaver=False)
    assert r.equity_nd_se is not None and r.equity_nd_se > 0.0
    assert r.equity_dt_se is not None and r.equity_dt_se > 0.0
    assert r.equity_double_gap_se is not None
    assert math.isfinite(r.equity_double_gap_se)
    assert 0.0 <= r.equity_double_gap_se <= r.equity_nd_se + r.equity_dt_se + 1e-6
    unpaired = math.hypot(r.equity_nd_se, r.equity_dt_se)
    assert r.equity_double_gap_se < unpaired


def test_match_rollout_reports_finite_paired_double_gap_se():
    a = BgBotAnalyzer(
        eval_level="rollout",
        n_trials=72,
        truncation_depth=5,
        decision_ply=1,
        parallel_threads=1,
        seed=42,
    )
    r = a.cube_action(ADVANTAGE_CONTACT, away1=5, away2=5)
    assert r.equity_nd_se is not None and r.equity_dt_se is not None
    assert r.equity_double_gap_se is not None
    assert math.isfinite(r.equity_double_gap_se)
    assert 0.0 <= r.equity_double_gap_se <= r.equity_nd_se + r.equity_dt_se + 1e-6
    assert r.equity_double_gap_se < math.hypot(r.equity_nd_se, r.equity_dt_se)


def test_uncapped_taken_beaver_double_gap_se_uses_scaled_covariance():
    a = BgBotAnalyzer(
        eval_level="rollout",
        n_trials=72,
        truncation_depth=4,
        decision_ply=1,
        parallel_threads=1,
        seed=42,
    )
    r = a.cube_action(BEAVER_BOARD, beaver=True)
    assert r.is_beaver
    assert r.equity_dt > -2.0
    assert r.equity_nd_se is not None and r.equity_dt_se is not None
    assert r.equity_double_gap_se is not None
    assert abs(r.equity_dt_se - r.equity_nd_se) - 1e-6 <= r.equity_double_gap_se
    assert r.equity_double_gap_se <= r.equity_dt_se + r.equity_nd_se + 1e-6
    assert r.equity_double_gap_se < math.hypot(r.equity_nd_se, r.equity_dt_se)


def test_dropped_beaver_double_gap_se_equals_nd_se():
    a = BgBotAnalyzer(
        eval_level="rollout",
        n_trials=36,
        truncation_depth=5,
        decision_ply=1,
        parallel_threads=1,
        seed=42,
    )
    r = a.cube_action(DROPPED_BEAVER_BOARD, beaver=True)
    assert r.is_beaver
    assert r.equity_dt == pytest.approx(-2.0, abs=1e-6)
    assert r.equity_dt_se == 0.0
    assert r.equity_double_gap_se == pytest.approx(r.equity_nd_se, abs=1e-6)


# Losing race (~30% win) where capped dead-beaver (4-cube) is strictly better for
# opponent than taking a live 2-cube, yet still takeable by the doubler (> -2.0).
CAPPED_BEAVER_BOARD = [0] * 26
CAPPED_BEAVER_BOARD[4] = 3
CAPPED_BEAVER_BOARD[5] = 3
CAPPED_BEAVER_BOARD[6] = 3
CAPPED_BEAVER_BOARD[23] = -2
CAPPED_BEAVER_BOARD[22] = -3
CAPPED_BEAVER_BOARD[21] = -4


def test_capped_dead_beaver_and_batched_target_se_report_double_gap_se():
    a = BgBotAnalyzer(
        eval_level="rollout",
        n_trials=36,
        truncation_depth=4,
        decision_ply=1,
        parallel_threads=2,
        seed=42,
        target_se=0.05,
        max_batches=3,
    )
    r = a.cube_action(CAPPED_BEAVER_BOARD, cube_value=1, max_cube_value=4, beaver=True)
    assert r.is_beaver
    assert r.equity_dt > -2.0
    assert r.equity_double_gap_se is not None
    assert math.isfinite(r.equity_double_gap_se)
    assert 0.0 <= r.equity_double_gap_se <= r.equity_nd_se + r.equity_dt_se + 1e-6
    assert r.equity_double_gap_se < math.hypot(r.equity_nd_se, r.equity_dt_se)
