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

# Losing race position with -2.0 < actual_dt < -1.0 so opponent beavers and
# the original doubler drops the beaver at -2.0 (#145, #171).
DROPPED_BEAVER_BOARD = [0] * 26
DROPPED_BEAVER_BOARD[4] = 1
DROPPED_BEAVER_BOARD[5] = 2
DROPPED_BEAVER_BOARD[6] = 2
DROPPED_BEAVER_BOARD[23] = -2
DROPPED_BEAVER_BOARD[24] = -3

# Extreme losing position (player guaranteed to lose a backgammon) where
# actual_dt < -2.0 so opponent is too good to beaver (beavering would let the
# doubler drop at -2.0, gifting equity back to the doubler; #171).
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
    """Issues #145, #171: beavered equity_dt clamps to -2.0 on -2.0 < actual_dt < -1.0."""
    an = BgBotAnalyzer(eval_level=eval_level, cubeful=True, parallel_threads=1)
    no_b = an.cube_action(
        DROPPED_BEAVER_BOARD, cube_value=1, cube_owner="centered",
        jacoby=False, beaver=False, max_cube_value=max_cube_value,
    )
    with_b = an.cube_action(
        DROPPED_BEAVER_BOARD, cube_value=1, cube_owner="centered",
        jacoby=False, beaver=True, max_cube_value=max_cube_value,
        incl_2ply_details=(eval_level in ("2ply", "3ply")),
    )
    assert no_b.is_beaver is False
    assert -2.0 < no_b.equity_dt < -1.0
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
    """Issues #145, #171, #172: rollout beaver drops at -2.0 with zero DT SE while exposing equity_dt_unbeavered_se."""
    w = default_weights()
    base = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    ro = bgbot_cpp.create_rollout_from_base(
        base, n_trials=36, truncation_depth=2, decision_ply=1, n_threads=1, seed=42,
    )
    owner = bgbot_cpp.CubeOwner.CENTERED
    no_b = ro.cube_decision(DROPPED_BEAVER_BOARD, 1, owner, jacoby=False, beaver=False)
    with_b = ro.cube_decision(DROPPED_BEAVER_BOARD, 1, owner, jacoby=False, beaver=True)
    assert -2.0 < no_b["equity_dt"] < -1.0
    assert with_b["is_beaver"] is True
    assert with_b["equity_dt"] == pytest.approx(-2.0, abs=1e-5)
    assert with_b["equity_dt_unbeavered"] == pytest.approx(no_b["equity_dt"], rel=1e-4)
    assert with_b["equity_dt_se"] == 0.0
    assert with_b["equity_dt_unbeavered_se"] > 0.0
    assert with_b["equity_dt_unbeavered_se"] == pytest.approx(no_b["equity_dt_se"], rel=1e-5)

    an = BgBotAnalyzer(
        eval_level="rollout", cubeful=True, parallel_threads=1,
        n_trials=36, truncation_depth=2, decision_ply=1, seed=42,
    )
    r_no_b = an.cube_action(
        DROPPED_BEAVER_BOARD, cube_value=1, cube_owner="centered",
        jacoby=False, beaver=False,
    )
    r = an.cube_action(
        DROPPED_BEAVER_BOARD, cube_value=1, cube_owner="centered",
        jacoby=False, beaver=True,
    )
    assert r.is_beaver is True
    assert r.equity_dt == pytest.approx(-2.0, abs=1e-5)
    assert r.equity_dt_se == 0.0
    assert r.equity_dt_unbeavered_se is not None
    assert r.equity_dt_unbeavered_se > 0.0
    assert r.equity_dt_unbeavered_se == pytest.approx(r_no_b.equity_dt_se, rel=1e-5)


@pytest.mark.parametrize("max_cube_value", [0, 4])
@pytest.mark.parametrize("eval_level", ["1ply", "2ply", "3ply"])
def test_too_good_to_beaver_does_not_force_beaver(eval_level, max_cube_value):
    """Issue #171: when actual_dt < -2.0, opponent must not beaver (dropping at -2.0 would help doubler)."""
    an = BgBotAnalyzer(eval_level=eval_level, cubeful=True, parallel_threads=1)
    no_b = an.cube_action(
        BAD_BOARD, cube_value=1, cube_owner="centered",
        jacoby=False, beaver=False, max_cube_value=max_cube_value,
    )
    with_b = an.cube_action(
        BAD_BOARD, cube_value=1, cube_owner="centered",
        jacoby=False, beaver=True, max_cube_value=max_cube_value,
    )
    assert no_b.equity_dt < -2.0
    assert with_b.is_beaver is False
    assert with_b.equity_dt == pytest.approx(no_b.equity_dt, rel=1e-4)
    assert with_b.equity_dt_unbeavered == pytest.approx(no_b.equity_dt, rel=1e-4)


def test_rollout_too_good_to_beaver_does_not_force_beaver():
    """Issue #171: rollout refuses suboptimal beaver when actual_dt < -2.0."""
    w = default_weights()
    base = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    ro = bgbot_cpp.create_rollout_from_base(
        base, n_trials=36, truncation_depth=2, decision_ply=1, n_threads=1, seed=42,
    )
    owner = bgbot_cpp.CubeOwner.CENTERED
    no_b = ro.cube_decision(BAD_BOARD, 1, owner, jacoby=False, beaver=False)
    with_b = ro.cube_decision(BAD_BOARD, 1, owner, jacoby=False, beaver=True)
    assert no_b["equity_dt"] < -2.0
    assert with_b["is_beaver"] is False
    assert with_b["equity_dt"] == pytest.approx(no_b["equity_dt"], rel=1e-4)


def test_dead_beaver_cv2_cap8_consistency_across_1ply_2ply_rollout():
    """Issue #171: cv=2, max_cube_value=8 dead-beaver agrees across 1-ply, 2-ply, and rollout."""
    an1 = BgBotAnalyzer(eval_level="1ply", cubeful=True, parallel_threads=1)
    an2 = BgBotAnalyzer(eval_level="2ply", cubeful=True, parallel_threads=1)
    r1 = an1.cube_action(
        BEAVER_BOARD, cube_value=2, cube_owner="centered",
        jacoby=True, beaver=True, max_cube_value=8,
    )
    r2 = an2.cube_action(
        BEAVER_BOARD, cube_value=2, cube_owner="centered",
        jacoby=True, beaver=True, max_cube_value=8,
    )
    r2_no_b = an2.cube_action(
        BEAVER_BOARD, cube_value=2, cube_owner="centered",
        jacoby=True, beaver=False, max_cube_value=8,
    )

    w = default_weights()
    base = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    ro = bgbot_cpp.create_rollout_from_base(
        base, n_trials=72, truncation_depth=4, decision_ply=1, n_threads=1, seed=42,
    )
    owner = bgbot_cpp.CubeOwner.CENTERED
    rr = ro.cube_decision(BEAVER_BOARD, 2, owner, jacoby=True, beaver=True, max_cube_value=8)
    rr_no_b = ro.cube_decision(BEAVER_BOARD, 2, owner, jacoby=True, beaver=False, max_cube_value=8)

    # Opponent never worsens their equity by beavering: beavered equity_dt <= unbeavered equity_dt.
    assert r1.equity_dt <= r1.equity_dt_unbeavered + 1e-6
    assert r2.equity_dt <= r2.equity_dt_unbeavered + 1e-6
    assert rr["equity_dt"] <= rr["equity_dt_unbeavered"] + 1e-6

    # On BEAVER_BOARD at cv=2, max_cube_value=8, taking at live 4-cube beats beavering to dead 8-cube.
    assert r2.is_beaver is False
    assert r2.equity_dt == pytest.approx(r2_no_b.equity_dt, rel=1e-4)
    assert rr["is_beaver"] is False
    assert rr["equity_dt"] == pytest.approx(rr_no_b["equity_dt"], rel=1e-4)

    # Eliminates the 0.966-equity divergence between 1-ply/2-ply and rollout.
    assert abs(rr["equity_dt"] - r2.equity_dt) < 0.25
    assert abs(rr["equity_dt"] - r1.equity_dt) < 0.25
