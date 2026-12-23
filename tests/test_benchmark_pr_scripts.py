# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Hendrik Reh
"""The Benchmark PR generators end a game on the winning move."""

import random
from pathlib import Path

import bgbot_cpp
import pytest


@pytest.fixture(autouse=True)
def scripts_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))


class FewestPips:
    """Prefer the fewest pips left, so every roll with a choice is a decision."""

    def evaluate_board(self, board, pre_move_board):
        return {"equity": -float(bgbot_cpp.pip_counts(board)[0])}


def last_checkers(opponent):
    """The player on roll has two checkers left and bears both off with any roll."""
    board = [0] * 26
    board[1] = 2
    for point, n in opponent.items():
        board[point] = -n
    return board


SINGLE = {20: 14}
GAMMON = {18: 15}
BACKGAMMON = {18: 14, 6: 1}


@pytest.mark.parametrize("opponent", [SINGLE, GAMMON, BACKGAMMON])
def test_checker_game_ends_on_the_winning_move(opponent, monkeypatch):
    import generate_benchmark_pr as generator

    monkeypatch.setattr(generator, "STARTING_BOARD", last_checkers(opponent))
    decisions, turns = generator.simulate_game(FewestPips(), random.Random(1))
    assert (decisions, turns) == ([], 1)


# The seeds decide who wins the opening roll.
@pytest.mark.parametrize(("seed", "winner"), [(5, 0), (1, 1)])
@pytest.mark.parametrize("opponent", [SINGLE, GAMMON, BACKGAMMON])
def test_centered_cube_wins_one_point(opponent, seed, winner, monkeypatch):
    import generate_cubeful_benchmark_pr as generator

    monkeypatch.setattr(generator, "STARTING_BOARD", last_checkers(opponent))
    checker, cube, turns, result = generator.simulate_game(
        FewestPips(), None, random.Random(seed))
    assert (checker, cube, turns) == ([], [], 1)
    assert (result["winner"], result["points"], result["double_passed"]) == (winner, 1, False)


@pytest.mark.parametrize(("opponent", "multiplier"), [(SINGLE, 1), (GAMMON, 2), (BACKGAMMON, 3)])
def test_gammons_count_after_a_double(opponent, multiplier, monkeypatch):
    import generate_cubeful_benchmark_pr as generator

    # Player 0 opens and cannot win at once; player 1 doubles, is taken and wins.
    board = bgbot_cpp.flip_board(last_checkers(opponent))
    cube = dict(equity_nd=0.0, equity_dt=0.9, equity_dp=1.0, should_double=True, should_take=True,
                probs=[0.5, 0, 0, 0, 0], cubeless_equity=0.0, cube_x=0.7, is_race=True)
    engine = type("Engine", (), {
        "CubeOwner": bgbot_cpp.CubeOwner,
        "evaluate_cube_decision_unified": staticmethod(lambda *args, **kwargs: cube),
    })
    weights = type("Weights", (), dict(strategy_type="", weight_paths_list=[], hidden_sizes_list=[]))
    monkeypatch.setattr(generator, "STARTING_BOARD", board)
    monkeypatch.setattr(generator, "bgbot_cpp", engine)
    monkeypatch.setattr(
        generator, "play_checkers",
        lambda strategy, board, dice, key: (
            board if board[1] != 2 else bgbot_cpp.possible_moves(board, *dice)[0], None))
    _, cubes, turns, result = generator.simulate_game(None, weights, random.Random(5))
    assert turns == 2
    assert [d["decision_type"] for d in cubes] == ["take"]
    assert result == {"winner": 1, "points": 2 * multiplier, "cube_value": 2,
                      "resigned": False, "double_passed": False}
