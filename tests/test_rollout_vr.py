# SPDX-License-Identifier: MPL-2.0
"""Regression tests for rollout seed=0xFFFFFFFF, bearoff VR selection-rule agreement,
and exact bearoff DB sync in Python rollout results (#131, #132)."""

from __future__ import annotations

import math

import bgbot_cpp
import pytest

pytestmark = pytest.mark.usefixtures("stage11r_default")  # exercises bundled stage11r engine

from neongammon import BgBotAnalyzer, STARTING_BOARD
from neongammon.weights import bearoff_db_path, default_weights


@pytest.fixture(scope="module")
def bearoff_db():
    db = bgbot_cpp.BearoffDB()
    path = bearoff_db_path()
    assert path is not None and db.load(path)
    return db


@pytest.fixture(scope="module")
def base_strategy():
    w = default_weights()
    return bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)


def test_rollout_seed_uint32_max_produces_valid_results(base_strategy):
    """seed = 0xFFFFFFFF must not collide with an uninitialized sentinel (#131)."""
    ro = bgbot_cpp.create_rollout_from_base(
        base_strategy,
        n_trials=36,
        truncation_depth=4,
        decision_ply=1,
        n_threads=1,
        seed=0xFFFFFFFF,
    )
    cl = ro.rollout_position(list(STARTING_BOARD))
    assert math.isfinite(cl.equity)
    assert math.isfinite(cl.std_error)
    assert 0.0 <= cl.mean_probs[0] <= 1.0

    cf = ro.cube_decision(list(STARTING_BOARD), 1, bgbot_cpp.CubeOwner.CENTERED)
    assert math.isfinite(cf["equity_nd"])
    assert math.isfinite(cf["equity_dt"])


def test_cubeful_bearoff_rollout_vr_has_zero_bias(base_strategy, bearoff_db):
    """1-ply & ultra-late cubeful bearoff rollouts must route move selection through
    BearoffDB so VR luck has zero mean (Selection-Rule Agreement, #132)."""
    # 6-checker bearoff position where cubeful trials stay inside bearoff DB.
    board = [0] * 26
    board[1], board[2], board[3], board[4], board[5], board[6] = 1, 1, 1, 1, 1, 1
    board[24], board[23], board[22], board[21], board[20], board[19] = -1, -1, -1, -1, -1, -1
    exact = bearoff_db.lookup_probs(board, post_move=False)
    exact_eq = 2.0 * exact[0] - 1.0 + exact[1] - exact[3]

    # Exercise both 1-ply decision_ply=1 and ultra_late_threshold=1 with BearoffDB attached.
    ro = bgbot_cpp.create_rollout_from_base(
        base_strategy,
        n_trials=144,
        truncation_depth=0,
        decision_ply=1,
        n_threads=1,
        seed=42,
        enable_vr=True,
        ultra_late_threshold=1,
        cubeful_trial_moves=True,
    )
    bgbot_cpp.rollout_set_bearoff_db(ro, bearoff_db)
    res = ro.cube_decision(board, 1, bgbot_cpp.CubeOwner.CENTERED)

    # With VR Selection-Rule Agreement intact, rolled-out cubeless equity is unbiased
    # around the exact bearoff DB value (within a few SEs; SE on 144 VR bearoff trials is tiny).
    assert res["cubeless_se"] < 0.05
    assert abs(res["cubeless_equity"] - exact_eq) < max(0.03, 4.0 * res["cubeless_se"])


def test_python_rollout_syncs_bearoff_equity_and_zeroes_ses(bearoff_db):
    """On bearoff DB hits, Python rollout must sync cubeless equity to DB probs
    and zero Monte Carlo cubeless/prob SEs (#132)."""
    # 15-checker bearoff position (all checkers in home boards).
    board = [0] * 26
    board[1], board[2], board[3], board[4], board[5], board[6] = 3, 2, 3, 2, 3, 2
    board[24], board[23], board[22], board[21], board[20], board[19] = -3, -2, -3, -2, -3, -2

    # Cube action rollout on bearoff board.
    az = BgBotAnalyzer(eval_level="rollout", n_trials=36, parallel_threads=1, bearoff_db=True)
    cube = az.cube_action(board, cube_value=1, cube_owner="centered")
    exact_pre = bearoff_db.lookup_probs(board, post_move=False)
    assert [cube.probs.win, cube.probs.gammon_win, cube.probs.backgammon_win,
            cube.probs.gammon_loss, cube.probs.backgammon_loss] == pytest.approx(exact_pre)
    assert cube.cubeless_equity == pytest.approx(cube.probs.equity, abs=1e-6)
    assert cube.cubeless_se == 0.0

    # Cubeless checker play rollout on bearoff board.
    az_cl = BgBotAnalyzer(
        eval_level="rollout", cubeful=False, n_trials=36, parallel_threads=1, bearoff_db=True,
    )
    cp_cl = az_cl.checker_play(board, 5, 3)
    rolled_cl = [m for m in cp_cl.moves if m.eval_level == "Rollout"]
    assert rolled_cl
    for m in rolled_cl:
        assert m.equity == pytest.approx(m.probs.equity, abs=1e-6)
        assert m.cubeless_equity == pytest.approx(m.probs.equity, abs=1e-6)
        assert m.prob_std_errors == [0.0] * 5
        assert m.std_error == 0.0

    # Cubeful checker play rollout on bearoff board.
    cp_cf = az.checker_play(board, 5, 3, cube_value=1, cube_owner="centered")
    rolled_cf = [m for m in cp_cf.moves if m.eval_level == "Rollout"]
    assert rolled_cf
    for m in rolled_cf:
        assert m.cubeless_equity == pytest.approx(m.probs.equity, abs=1e-6)
        assert m.prob_std_errors == [0.0] * 5


def test_move1_cache_respects_decision_ply_ge_2(base_strategy):
    """Move 1 must use *checker_strat_ when decision_ply >= 2, not 1-ply Move1Cache::chosen (#144)."""
    # Use truncation_depth=2, enable_vr=False, ultra_late_threshold=9999, truncation_ply=1:
    # move 0 and move 1 are played out and then truncated at 1-ply. If move 1 silently
    # downgraded to 1-ply Move1Cache::chosen, a position where 1-ply and 2-ply pick
    # identically on move 0 (or across a 36-trial batch) would still differ on move 1.
    # Starting from a post-move contact board (only move 0 + move 1 played):
    board = list(STARTING_BOARD)
    ro1 = bgbot_cpp.create_rollout_from_base(
        base_strategy,
        n_trials=36,
        truncation_depth=2,
        decision_ply=1,
        truncation_ply=1,
        enable_vr=False,
        ultra_late_threshold=9999,
        n_threads=1,
        seed=42,
    )
    ro2 = bgbot_cpp.create_rollout_from_base(
        base_strategy,
        n_trials=36,
        truncation_depth=2,
        decision_ply=2,
        truncation_ply=1,
        enable_vr=False,
        ultra_late_threshold=9999,
        n_threads=1,
        seed=42,
    )
    r1 = ro1.rollout_position(board)
    r2 = ro2.rollout_position(board)
    assert r1.equity != pytest.approx(r2.equity, abs=1e-6)

    # Specifically isolate move 1 by passing a forced-pass move-0 position:
    # opponent (who moves on move 0 of rollout_position) is on the bar against a closed board,
    # so move 0 is a forced pass for all 21 rolls, and ONLY move 1's decision differs.
    closed_move0 = [0] * 26
    closed_move0[1] = 2
    closed_move0[2] = 2
    closed_move0[3] = 2
    closed_move0[4] = 2
    closed_move0[5] = 2
    closed_move0[6] = 2
    closed_move0[13] = 3
    closed_move0[0] = 1        # opponent on bar (forced pass on move 0!)
    closed_move0[20] = -4
    closed_move0[21] = -5
    closed_move0[22] = -5

    r1_m1 = ro1.rollout_position(closed_move0)
    r2_m1 = ro2.rollout_position(closed_move0)
    assert r1_m1.equity != pytest.approx(r2_m1.equity, abs=1e-6)


def test_decision_ply_2_vr_has_zero_mean_bias(base_strategy):
    """At decision_ply=2, VR luck must use 1-ply roll_best_probs[actual_idx] so E[luck]==0 (#144)."""
    # With n_trials=36 (exact stratified 1st roll, random 2nd roll) and truncation_depth=2,
    # comparing VR-on vs VR-off over multiple seeds measures the mean VR adjustment E[luck].
    # Before #144, evaluating the 2-ply-chosen move at 1-ply caused systematic E[luck] != 0.
    board = list(STARTING_BOARD)
    diffs = []
    for seed in range(1, 9):
        ro_vr = bgbot_cpp.create_rollout_from_base(
            base_strategy,
            n_trials=36,
            truncation_depth=2,
            decision_ply=2,
            truncation_ply=1,
            enable_vr=True,
            ultra_late_threshold=9999,
            n_threads=1,
            seed=seed,
        )
        ro_novr = bgbot_cpp.create_rollout_from_base(
            base_strategy,
            n_trials=36,
            truncation_depth=2,
            decision_ply=2,
            truncation_ply=1,
            enable_vr=False,
            ultra_late_threshold=9999,
            n_threads=1,
            seed=seed,
        )
        diffs.append(ro_vr.rollout_position(board).equity - ro_novr.rollout_position(board).equity)
    mean_diff = sum(diffs) / len(diffs)
    # E[vr - novr] = -E[luck] must be statistically consistent with 0.
    assert abs(mean_diff) < 0.03, f"2-ply VR bias too large: mean(vr - novr) = {mean_diff:+.5f}"
