# SPDX-License-Identifier: MPL-2.0
"""Regression tests for match-play and cube_value validation across C++/pybind11 (#128)."""

from __future__ import annotations

import bgbot_cpp
import pytest

pytestmark = pytest.mark.usefixtures("stage11r_default")  # exercises bundled stage11r engine

from neongammon import BgBotAnalyzer, STARTING_BOARD, batch_post_move_evaluate
from neongammon.weights import default_weights


@pytest.fixture(scope="module")
def base_and_weights():
    w = default_weights()
    base = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    mp = bgbot_cpp.create_multipy_from_base(base, n_plies=2, parallel_evaluate=False)
    ro = bgbot_cpp.create_rollout_from_base(
        base, n_trials=4, truncation_depth=2, decision_ply=1, n_threads=1, seed=42,
    )
    return w, base, mp, ro


@pytest.mark.parametrize("bad_cv", [0, -1, -2, 3, 65536])
def test_pybind_cube_entry_points_reject_invalid_cube_value(base_and_weights, bad_cv):
    w, base, mp, ro = base_and_weights
    owner = bgbot_cpp.CubeOwner.CENTERED
    board = list(STARTING_BOARD)
    probs = [0.55, 0.12, 0.01, 0.10, 0.01]

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.CubeInfo(cube_value=bad_cv)

    ci = bgbot_cpp.CubeInfo()
    with pytest.raises(ValueError, match="cube_value"):
        ci.cube_value = bad_cv
    assert ci.cube_value == 1

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.cl2cf(probs, bad_cv, owner, 0.68, 5, 5, False, False)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.match_live_cash_points(5, 5, bad_cv, False)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.can_double_match(5, 5, bad_cv, owner, False)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.cubeless_mwc(probs, 5, 5, bad_cv, False)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.eq2mwc(0.1, 5, 5, bad_cv, False)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.mwc2eq(0.55, 5, 5, bad_cv, False)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.cube_decision_1ply(probs, bad_cv, owner, 0.68, 5, 5, False, False)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.evaluate_cube_decision_unified(
            board, bad_cv, owner, w.strategy_type, w.weight_paths_list, w.hidden_sizes_list,
            strategy=base,
        )

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.cube_decision_nply_unified(
            board, bad_cv, owner, 2, w.strategy_type, w.weight_paths_list, w.hidden_sizes_list,
            strategy=base,
        )

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.batch_evaluate_positions([(board, bad_cv, owner)], base, n_threads=1)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.batch_evaluate_post_move([(board, owner, bad_cv)], base, n_threads=1)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.batch_checker_play(
            [{"board": board, "die1": 3, "die2": 1, "cube_value": bad_cv, "cube_owner": owner}],
            base, n_threads=1,
        )

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.checker_play_nply(board, 3, 1, base, mp, cube_value=bad_cv, cube_owner=owner)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.cubeful_equity_nply(board, owner, base, n_plies=1, cube_value=bad_cv)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.cubeful_probs_nply(board, owner, base, n_plies=1, cube_value=bad_cv)

    with pytest.raises(ValueError, match="cube_value"):
        bgbot_cpp.cubeful_probs_and_equity_nply(board, owner, base, n_plies=1, cube_value=bad_cv)

    with pytest.raises(ValueError, match="cube_value"):
        ro.cube_decision(board, bad_cv, owner)

    with pytest.raises(ValueError, match="cube_value"):
        ro.cubeful_evaluate_board(board, board, cube_value=bad_cv, owner=owner)


def test_valid_power_of_two_cube_values_accepted():
    probs = [0.55, 0.12, 0.01, 0.10, 0.01]
    owner = bgbot_cpp.CubeOwner.CENTERED
    for exp in range(16):
        cv = 1 << exp  # 1 .. 32768
        ci = bgbot_cpp.CubeInfo(cube_value=cv)
        assert ci.cube_value == cv
        ci.cube_value = cv
        cd = bgbot_cpp.cube_decision_1ply(probs, cv, owner, 0.68)
        assert cd.equity_nd == pytest.approx(cd.equity_nd)


def test_match_live_cash_points_and_cl2cf_honor_max_cube_value():
    """Issue #152: get_match_points must honor max_cube_value (dead-2-cube at 7a/7a)."""
    cp_unlim, ocp_unlim = bgbot_cpp.match_live_cash_points(
        7, 7, 1, False, 0.2, 0.01, 0.2, 0.01, max_cube_value=0,
    )
    cp_cap2, ocp_cap2 = bgbot_cpp.match_live_cash_points(
        7, 7, 1, False, 0.2, 0.01, 0.2, 0.01, max_cube_value=2,
    )
    assert abs(cp_cap2 - cp_unlim) > 1e-3
    assert cp_cap2 == pytest.approx(ocp_cap2, abs=1e-6)

    probs = [0.65, 0.13, 0.0065, 0.07, 0.0035]
    eq_unlim = bgbot_cpp.cl2cf(
        probs, 1, bgbot_cpp.CubeOwner.CENTERED, 0.68,
        away1=7, away2=7, is_crawford=False, jacoby=False, max_cube_value=0,
    )
    eq_cap2 = bgbot_cpp.cl2cf(
        probs, 1, bgbot_cpp.CubeOwner.CENTERED, 0.68,
        away1=7, away2=7, is_crawford=False, jacoby=False, max_cube_value=2,
    )
    assert abs(eq_cap2 - eq_unlim) > 1e-3

    # Auto-redouble suppression: at 2a/5a cv=1, max_cube_value=2 blocks auto-redouble to 4.
    cp_2a5a_unlim, _ = bgbot_cpp.match_live_cash_points(
        2, 5, 1, False, 0.2, 0.0, 0.2, 0.0, max_cube_value=0,
    )
    cp_2a5a_cap2, _ = bgbot_cpp.match_live_cash_points(
        2, 5, 1, False, 0.2, 0.0, 0.2, 0.0, max_cube_value=2,
    )
    assert abs(cp_2a5a_cap2 - cp_2a5a_unlim) > 1e-3


def test_post_move_1ply_match_max_cube_value_parity():
    """Issue #173: _janowski_1ply_equity must forward max_cube_value in match play."""
    board = list(STARTING_BOARD)
    # Apply opening 3-1 (8/5 6/5) for a realistic post-move position.
    board[8] -= 1
    board[6] -= 1
    board[5] += 2
    analyzer = BgBotAnalyzer(eval_level="1ply", parallel_threads=1)
    kwargs = dict(
        cube_owner="centered",
        cube_value=1,
        away1=9,
        away2=9,
        is_crawford=False,
    )
    scalar_cap2 = analyzer.post_move_analytics(board, max_cube_value=2, **kwargs)
    batch_cap2 = batch_post_move_evaluate(
        [{"board": board, "max_cube_value": 2, **kwargs}],
        eval_level="1ply",
        n_threads=1,
    )[0]
    scalar_unlim = analyzer.post_move_analytics(board, max_cube_value=0, **kwargs)
    batch_unlim = batch_post_move_evaluate(
        [{"board": board, "max_cube_value": 0, **kwargs}],
        eval_level="1ply",
        n_threads=1,
    )[0]

    assert scalar_cap2.cubeful_equity == pytest.approx(batch_cap2.cubeful_equity, abs=1e-6)
    assert scalar_unlim.cubeful_equity == pytest.approx(batch_unlim.cubeful_equity, abs=1e-6)
    assert abs(scalar_cap2.cubeful_equity - scalar_unlim.cubeful_equity) > 1e-4


