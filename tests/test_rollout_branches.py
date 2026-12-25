# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Stage 13 cube rollouts roll the same dice for no double and double/take, but
each branch must play its own board: the best play depends on the cube."""

import numpy as np
import pytest

import bgbot_cpp
from neongammon import BgBotAnalyzer, WeightConfig, flip_board

BACKGAME = [0, 2, -2, -3, 2, 3, 3, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -2, -2, -1, -1, -2, 0]
CONTACT = [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0]
BEAVER = [0, 0, -2, 2, 3, -3, 3, 0, 6, 0, 0, 0, -1, 0, 0, -1, 0, -2, -2, -2, 0, -2, 1, 0, 0, 0]


def analyzer(level, **kwargs):
    kwargs.setdefault("parallel_threads", 4)
    return BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level=level, **kwargs)


@pytest.mark.parametrize("depth", [1, 2])
def test_take_branch_plays_for_the_taken_cube(depth):
    # Over all first rolls, or all pairs of the first two, luck averages to zero.
    # So the take can be worked out from 1-ply plays without the rollout code.
    one = analyzer("1ply")
    rolls = [(hi, lo, 1 if lo == hi else 2) for hi in range(1, 7) for lo in range(1, hi + 1)]
    total = 0.0
    for d1, d2, w1 in rolls:
        first = one.checker_play(BACKGAME, d1, d2, 2, "opponent").moves[0]
        reply = flip_board(first.board)
        cube = one.cube_action(reply, 2, "player")
        assert not cube.should_double
        if depth == 1:
            total -= w1 * cube.equity_nd
            continue
        for d3, d4, w2 in rolls:
            second = one.checker_play(reply, d3, d4, 2, "player").moves[0]
            total += w1 * w2 * one.cube_action(flip_board(second.board), 2, "opponent").equity_nd

    trials = 36 ** depth
    rollout = analyzer("rollout", n_trials=trials, decision_ply=1, truncation_depth=depth)
    assert rollout.cube_action(BACKGAME).equity_dt == pytest.approx(2 * total / trials, abs=1e-5)


@pytest.mark.parametrize("level, board, cube, owner, rules, taken", [
    ("truncated3", BACKGAME, 1, "centered", {}, 2),
    ("truncated2", BACKGAME, 1, "centered", {}, 2),
    ("truncated2", CONTACT, 2, "player", {"beaver": False}, 4),
    ("truncated1", CONTACT, 1, "centered", {"away1": 5, "away2": 3}, 2),
    ("truncated1", BEAVER, 1, "centered", {"max_cube_value": 8}, 4),
])
def test_take_branch_matches_a_rollout_from_the_taken_cube(level, board, cube, owner, rules, taken):
    rollout = analyzer(level, seed=42)
    both = rollout.cube_action(board, cube, owner, **rules)
    assert both.is_beaver == (taken == 4 * cube)
    alone = rollout.cube_action(board, taken, "opponent", **rules)

    def at_starting_cube(equity):
        if "away1" in rules:
            score = rules["away1"], rules["away2"]
            return bgbot_cpp.mwc2eq(bgbot_cpp.eq2mwc(equity, *score, taken), *score, cube)
        return equity * taken / cube

    dt = at_starting_cube(alone.equity_nd)
    se = at_starting_cube(alone.equity_nd + alone.equity_nd_se) - dt
    assert both.equity_dt == pytest.approx(dt, abs=1e-5)
    assert both.equity_dt_se == pytest.approx(se, abs=1e-5)
    assert both.outcomes_dt.win == pytest.approx(alone.outcomes_nd.win, abs=1e-5)


@pytest.mark.parametrize("ply, board", [(1, BACKGAME), (2, CONTACT)])
def test_full_rollout_pairs_two_recorded_branches(ply, board):
    rollout = analyzer("rollout", n_trials=72, seed=42, decision_ply=ply)
    both = rollout.cube_action(board)
    assert not both.is_beaver
    nd = rollout.record_paths(board)
    dt = rollout.record_paths(board, 2, "opponent", basis_cube_value=1)

    # The dice stay paired after the boards differ. A pass rolls no dice.
    def rolled(paths, trial):
        start = paths["step_offset"][trial]
        end = start + paths["n_steps"][trial]
        if paths["cube_action"][end - 1] == 4:
            end -= 1
        return paths["dice"][start:end]

    for trial in range(nd["n_trials"]):
        left, right = rolled(nd, trial), rolled(dt, trial)
        n = min(len(left), len(right))
        np.testing.assert_array_equal(left[:n], right[:n])

    first_dice = nd["dice"][nd["step_offset"]]
    if board == BACKGAME:
        # After 43, the opponent cashes with a centered cube whatever 21 plays, so
        # all plays tie. With the cube on 2 the 23-point anchor has to stay.
        second_dice = nd["dice"][nd["step_offset"] + 1]
        trial, = np.flatnonzero((first_dice == [4, 3]).all(axis=1) & (second_dice == [2, 1]).all(axis=1))
        i, j = nd["step_offset"][trial], dt["step_offset"][trial]
        np.testing.assert_array_equal(nd["board_after"][i], dt["board_after"][j])
        assert nd["board_after"][i + 1, 23] == 1
        assert dt["board_after"][j + 1, 23] == 2

    def without_luck(paths):
        luck = np.where(paths["luck_valid"], paths["luck"], 0.0)
        return paths["raw"] - np.add.reduceat(luck, paths["step_offset"])

    x, y = without_luck(nd), without_luck(dt)
    assert both.equity_nd == pytest.approx(x.mean(), abs=2e-6)
    assert both.equity_dt == pytest.approx(y.mean(), abs=2e-6)

    # The error of the difference is estimated within each first roll.
    gap = y - x
    variance = 0.0
    for roll in np.unique(first_dice, axis=0):
        sample = gap[(first_dice == roll).all(axis=1)]
        variance += len(sample) * sample.var(ddof=1)
    assert both.equity_double_gap_se == pytest.approx(np.sqrt(variance) / len(x), abs=2e-6)
