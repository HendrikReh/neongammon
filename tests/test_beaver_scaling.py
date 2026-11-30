# SPDX-License-Identifier: MPL-2.0
"""Regression tests for money beaver 2x scaling on SEs, bindings, and runtime_info (#133)."""

from __future__ import annotations

import json

import bgbot_cpp
import pytest

from neongammon import flip_board, runtime_info
from neongammon.weights import default_weights

# Money position where player is clearly behind so opponent beavers a double.
BEAVER_BOARD = [0] * 26
BEAVER_BOARD[1] = 2
BEAVER_BOARD[4] = 3
BEAVER_BOARD[5] = 4
BEAVER_BOARD[6] = 6
BEAVER_BOARD[24] = -5
BEAVER_BOARD[23] = -5
BEAVER_BOARD[22] = -5


def test_runtime_info_advertises_beaver_se_scaled():
    info = runtime_info()
    assert info["beaver_se_scaled"] is True
    decoded = json.loads(json.dumps(info))
    assert decoded["beaver_se_scaled"] is True


def test_cube_decision_binding_exposes_is_beaver():
    losing_probs = [0.25, 0.01, 0.0, 0.15, 0.0]
    cd_no_beaver = bgbot_cpp.cube_decision_1ply(
        losing_probs, 1, bgbot_cpp.CubeOwner.CENTERED, 0.68, jacoby=True, beaver=False,
    )
    cd_beaver = bgbot_cpp.cube_decision_1ply(
        losing_probs, 1, bgbot_cpp.CubeOwner.CENTERED, 0.68, jacoby=True, beaver=True,
    )
    assert cd_no_beaver.is_beaver is False
    assert cd_beaver.is_beaver is True
    assert cd_beaver.equity_dt == pytest.approx(2.0 * cd_no_beaver.equity_dt, rel=1e-5)


def test_rollout_beaver_scales_equity_dt_and_se_by_2x():
    w = default_weights()
    base = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    ro = bgbot_cpp.create_rollout_from_base(
        base, n_trials=36, truncation_depth=4, decision_ply=1, n_threads=1, seed=42,
    )
    owner = bgbot_cpp.CubeOwner.CENTERED

    res_no_beaver = ro.cube_decision(BEAVER_BOARD, 1, owner, jacoby=True, beaver=False)
    res_beaver = ro.cube_decision(BEAVER_BOARD, 1, owner, jacoby=True, beaver=True)

    assert res_no_beaver["is_beaver"] is False
    assert res_beaver["is_beaver"] is True
    assert res_beaver["equity_dt"] == pytest.approx(2.0 * res_no_beaver["equity_dt"], rel=1e-5)
    assert res_beaver["equity_dt_se"] > 0.0
    assert res_beaver["equity_dt_se"] == pytest.approx(
        2.0 * res_no_beaver["equity_dt_se"], rel=1e-5,
    )

    # cubeful_evaluate_board also exposes is_beaver.
    post_board = flip_board(BEAVER_BOARD)
    eval_res = ro.cubeful_evaluate_board(
        post_board, post_board, cube_value=1, owner=owner, jacoby=True, beaver=True,
    )
    assert "is_beaver" in eval_res
    assert isinstance(eval_res["is_beaver"], bool)
    assert eval_res["is_beaver"] is True
