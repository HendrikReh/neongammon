# SPDX-License-Identifier: MPL-2.0
"""Regression tests for match-play and cube_value validation across C++/pybind11 (#128)."""

from __future__ import annotations

import bgbot_cpp
import pytest

from neongammon import STARTING_BOARD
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
