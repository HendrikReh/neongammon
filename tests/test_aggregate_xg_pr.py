# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Hendrik Reh
"""aggregate_xg_pr.py finds the decisions where the re-evaluation differs from XG."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from neongammon import STARTING_BOARD, flip_board, possible_moves

BOARD = list(STARTING_BOARD)
PLAYED, XG_BEST = [list(m) for m in possible_moves(BOARD, 3, 1)[:2]]


class Analyzer:
    """Doubles, takes and prefers the move that was played."""

    def __init__(self):
        self.calls = []

    def cube_action(self, board, **context):
        self.calls.append(("cube", list(board), context))
        return SimpleNamespace(equity_nd=0.4, equity_dt=0.5, equity_dp=1.0)

    def checker_play(self, board, die1, die2, **context):
        self.calls.append(("checker", list(board), context))
        return SimpleNamespace(moves=[
            SimpleNamespace(board=PLAYED, equity=0.2, eval_level="Rollout"),
            SimpleNamespace(board=XG_BEST, equity=0.1, eval_level="Rollout")])


@pytest.fixture
def find(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import aggregate_xg_pr as agg

    analyzer = Analyzer()
    monkeypatch.setattr(agg, "_re_eval_analyzer", analyzer)

    def find(turn, cache=None, **game):
        disputes = agg._find_disputes_in_game(
            "a.xg", [turn], {} if cache is None else cache, tmp_path / "cache.jsonl", 0, **game)
        return disputes, analyzer.calls
    return find


def double_and_play(player):
    """The player doubles, is taken and plays 3-1. XG would not double, would pass and play XG_BEST."""
    def view(board):
        return list(board) if player == "user" else list(flip_board(board))
    return {
        "turn_number": 4, "player": player, "dice": [3, 1],
        "board_before": view(BOARD), "board_after": view(PLAYED),
        "is_cube_decision": True, "cube_action": "double/take",
        "cube_analysis": dict(equity_nd=1.05, equity_dt=1.2, equity_dp=1.0,
                              should_double=False, should_take=False),
        "is_checker_decision": True,
        "checker_analysis": [dict(board=XG_BEST, equity=0.3), dict(board=PLAYED, equity=0.27)],
    }


@pytest.mark.parametrize(("player", "other"), [("user", "bot"), ("bot", "user")])
def test_finds_all_three_kinds_of_disputes(player, other, find):
    disputes, calls = find(double_and_play(player))
    assert [(d.decision_type, d.deciding_player) for d in disputes] == [
        ("doubler", player), ("responder", other), ("checker", player)]
    assert [d.xg_measured_error for d in disputes] == pytest.approx([0.05, 0.2, 0.03])
    # The checker play comes after the take, so the opponent owns the cube.
    assert [(d.cube_value, d.cube_owner) for d in disputes] == [
        (1, "centered"), (1, "centered"), (2, "opponent")]
    assert all(d.board == BOARD and d.turn_player == player for d in disputes)
    assert [kind for kind, *_ in calls] == ["cube", "checker"]


def test_reads_the_score_from_the_side_of_the_player_on_roll(find):
    disputes, calls = find(double_and_play("bot"), game_number=2, score1_start=1, score2_start=3,
                           match_length=7)
    assert {(d.away1, d.away2, d.game_number) for d in disputes} == {(4, 6, 2)}
    assert all((c["away1"], c["away2"]) == (4, 6) for *_, c in calls)


def test_uses_the_cache_and_skips_decisions_where_xg_agrees(find):
    cache = {}
    first, calls = find(double_and_play("user"), cache)
    calls.clear()
    assert find(double_and_play("user"), cache) == (first, [])

    turn = double_and_play("user")
    turn["cube_analysis"].update(should_double=True, should_take=True)
    turn["checker_analysis"].reverse()
    assert find(turn) == ([], [])
