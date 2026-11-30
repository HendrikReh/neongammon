# SPDX-License-Identifier: MPL-2.0
"""Regression tests for money beaver 2x scaling on SEs, bindings, and runtime_info (#133)."""

from __future__ import annotations

import json

import bgbot_cpp
import pytest

from neongammon import BgBotAnalyzer, flip_board, runtime_info
from neongammon.weights import default_weights

# Money position where player is moderately behind (-1.0 < actual_dt < 0.0) so
# opponent beavers a double and the doubler takes the beaver (not dropped).
BEAVER_BOARD = [0] * 26
BEAVER_BOARD[1] = 4
BEAVER_BOARD[4] = 4
BEAVER_BOARD[5] = 4
BEAVER_BOARD[6] = 3
BEAVER_BOARD[24] = -4
BEAVER_BOARD[23] = -4
BEAVER_BOARD[21] = -4
BEAVER_BOARD[20] = -3

# Extreme losing position (player guaranteed to lose a backgammon) where
# actual_dt < -1.0 so the original doubler drops the beaver at -2.0 (#145).
BAD_BOARD = [0] * 26
BAD_BOARD[24] = -1
BAD_BOARD[23] = 15


def test_runtime_info_advertises_beaver_se_scaled():
    info = runtime_info()
    assert info["beaver_se_scaled"] is True
    assert info["beaver_drop_clamped"] is True
    decoded = json.loads(json.dumps(info))
    assert decoded["beaver_se_scaled"] is True
    assert decoded["beaver_drop_clamped"] is True


def test_cube_decision_binding_exposes_is_beaver():
    losing_probs = [0.42, 0.02, 0.0, 0.04, 0.0]
    cd_no_beaver = bgbot_cpp.cube_decision_1ply(
        losing_probs, 1, bgbot_cpp.CubeOwner.CENTERED, 0.68, jacoby=True, beaver=False,
    )
    cd_beaver = bgbot_cpp.cube_decision_1ply(
        losing_probs, 1, bgbot_cpp.CubeOwner.CENTERED, 0.68, jacoby=True, beaver=True,
    )
    assert cd_no_beaver.is_beaver is False
    assert cd_beaver.is_beaver is True
    assert -1.0 < cd_no_beaver.equity_dt < 0.0
    assert cd_beaver.equity_dt == pytest.approx(2.0 * cd_no_beaver.equity_dt, rel=1e-5)
    assert cd_beaver.equity_dt_unbeavered == pytest.approx(cd_no_beaver.equity_dt, rel=1e-5)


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
    assert -1.0 < res_no_beaver["equity_dt"] < 0.0
    assert res_beaver["equity_dt"] == pytest.approx(2.0 * res_no_beaver["equity_dt"], rel=1e-5)
    assert res_beaver["equity_dt_unbeavered"] == pytest.approx(res_no_beaver["equity_dt"], rel=1e-5)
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


@pytest.mark.parametrize("max_cube_value", [0, 4])
@pytest.mark.parametrize("eval_level", ["1ply", "2ply", "3ply"])
def test_beaver_drop_floor_and_unbeavered_dt_preserved(eval_level, max_cube_value):
    """Issue #145: beavered equity_dt clamps to -2.0 while equity_dt_unbeavered preserves actual_dt."""
    an = BgBotAnalyzer(eval_level=eval_level, cubeful=True, parallel_threads=1)
    no_b = an.cube_action(
        BAD_BOARD, cube_value=1, cube_owner="centered",
        jacoby=False, beaver=False, max_cube_value=max_cube_value,
    )
    with_b = an.cube_action(
        BAD_BOARD, cube_value=1, cube_owner="centered",
        jacoby=False, beaver=True, max_cube_value=max_cube_value,
        incl_2ply_details=(eval_level in ("2ply", "3ply")),
    )
    assert no_b.is_beaver is False
    assert no_b.equity_dt < -1.0
    assert with_b.is_beaver is True
    assert with_b.equity_dt == pytest.approx(-2.0, abs=1e-5)
    assert with_b.equity_dt_unbeavered == pytest.approx(no_b.equity_dt, rel=1e-4)

    # When max_cube_value == 4*cv, 3-ply details must not overflow to cv=8 (no roll > 4*3=12 or < -12).
    if eval_level == "3ply" and max_cube_value == 4:
        assert with_b.details is not None
        for pr in with_b.details["dt"]:
            assert abs(pr["cubeful_equity"]) <= 12.0 + 1e-4
            for opp in pr.get("opponent_rolls", []):
                assert abs(opp["cubeful_equity"]) <= 12.0 + 1e-4


def test_rollout_beaver_drop_floor_and_unbeavered_dt():
    """Issue #145: rollout beaver drops at -2.0 with zero DT SE while preserving equity_dt_unbeavered."""
    w = default_weights()
    base = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    ro = bgbot_cpp.create_rollout_from_base(
        base, n_trials=36, truncation_depth=2, decision_ply=1, n_threads=1, seed=42,
    )
    owner = bgbot_cpp.CubeOwner.CENTERED
    no_b = ro.cube_decision(BAD_BOARD, 1, owner, jacoby=False, beaver=False)
    with_b = ro.cube_decision(BAD_BOARD, 1, owner, jacoby=False, beaver=True)
    assert with_b["is_beaver"] is True
    assert with_b["equity_dt"] == pytest.approx(-2.0, abs=1e-5)
    assert with_b["equity_dt_unbeavered"] == pytest.approx(no_b["equity_dt"], rel=1e-4)
    assert with_b["equity_dt_se"] == 0.0
