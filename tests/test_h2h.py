# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Verify luck-adjusted head-to-head runner, luck scoring, gammonless H2H, and GNUbg hint parsing."""
from __future__ import annotations

from math import fsum, sqrt
from pathlib import Path
from random import Random
from statistics import covariance, variance
from types import SimpleNamespace

import numpy as np
import pytest

from neongammon import BgBotAnalyzer, GameConfig, STARTING_BOARD, WeightConfig, simulate_game
from neongammon import h2h
from neongammon.gnubg import _hint_board


class Reference:
    def __init__(self):
        self.calls = []

    def cube_action(self, board, **kwargs):
        self.calls.append(kwargs)
        scores = [{"die1": lo, "die2": hi, "cubeful_equity": board[0] + (lo + hi) / 10}
                  for lo, hi in sorted(h2h._ROLLS)]
        return SimpleNamespace(details={"nd": scores})


def test_opening_centers_both_openers_and_excludes_doubles(monkeypatch):
    monkeypatch.setattr(h2h, "STARTING_BOARD", [1])
    monkeypatch.setattr(h2h, "flip_board", lambda board: [10])
    table = h2h._LuckScorer(Reference(), GameConfig())._opening_table()
    assert len(table) == 30
    assert all(lo != hi for (_, (lo, hi)) in table)
    assert fsum(table.values()) == pytest.approx(0)
    assert table[1, (1, 2)] == pytest.approx(1.3 + 4.5)
    assert table[2, (1, 2)] == pytest.approx(-10.3 + 4.5)


def test_uses_post_take_cube_and_reference_roll_and_skips_cube_pass():
    reference = Reference()
    scorer = h2h._LuckScorer(reference, GameConfig(jacoby=False, max_cube_value=8))
    game = {"turns": [
        {"player": 1, "dice": [6, 1]},
        {"player": 2, "dice": [6, 6], "board": [0], "post_board": [1000],
         "cube_action": "double/take", "cube_value": 2, "cube_owner": "player",
         "checker_cube_value": 4, "checker_cube_owner": "opponent"},
        {"player": 1, "dice": None, "cube_action": "double/pass"},
    ]}
    assert scorer.score(game) == pytest.approx(-1.3)
    assert len(reference.calls) == 2
    assert reference.calls[-1] == dict(cube_value=4, cube_owner="opponent",
                                      jacoby=False, beaver=False, max_cube_value=8,
                                      incl_2ply_details=True)


def test_custom_start_centers_all_first_rolls_after_cube_decision():
    reference = Reference()
    board = [0, -2, -2, 0, 0, -1, 5, -1, 3, 0, 0, 0, -2,
             5, 0, 0, 0, -2, -1, -3, -1, 0, 0, 0, 2, 0]
    config = GameConfig(start_board=tuple(board), player_on_roll=2)
    scorer = h2h._LuckScorer(reference, config)
    turn = {"player": 2, "board": board, "cube_action": "double/take",
            "checker_cube_value": 2, "checker_cube_owner": "opponent"}
    values = [scorer.score({"turns": [dict(turn, dice=[a, b])]})
              for a in range(1, 7) for b in range(1, 7)]
    assert values[-1] == pytest.approx(-1.0)
    assert fsum(values) == pytest.approx(0)
    assert scorer.score({"turns": [dict(turn, dice=None, cube_action="double/pass")]}) == 0
    assert len(reference.calls) == 36
    assert all(call["cube_value"] == 2 and call["cube_owner"] == "opponent"
               for call in reference.calls)


def test_rejects_duplicate_meant_to_replace_a_roll():
    class IncompleteReference(Reference):
        def cube_action(self, board, **kwargs):
            result = super().cube_action(board, **kwargs)
            result.details["nd"][-1] = result.details["nd"][0]
            return result

    with pytest.raises(ValueError, match="complete.*21-roll"):
        h2h._LuckScorer(IncompleteReference(), GameConfig())._opening_table()


def test_native_dead_cube_reference_bearoff():
    board = [0] * 26
    board[6], board[24] = 1, -1
    native = BgBotAnalyzer(eval_level="2ply", parallel_threads=1)
    scorer = h2h._LuckScorer(native, GameConfig(max_cube_value=4))
    values = scorer._table(board, 4, "player")
    assert values[1, 1] == pytest.approx(-1)
    assert values[2, 2] == pytest.approx(1)
    assert fsum(value * (1 if lo == hi else 2) for (lo, hi), value in values.items()) / 36 == pytest.approx(0.5)


@pytest.mark.parametrize("jacoby,cube,owner,multiplier", [
    (True, 1, "centered", 1), (False, 1, "centered", 3), (True, 2, "player", 3),
])
def test_native_terminal_scoring(jacoby, cube, owner, multiplier):
    board = [0] * 26
    board[1], board[2] = 1, -15
    reference = BgBotAnalyzer(eval_level="2ply", parallel_threads=1)
    scorer = h2h._LuckScorer(reference, GameConfig(jacoby=jacoby))
    assert scorer._table(board, cube, owner)[1, 2] == pytest.approx(multiplier)


def test_one_point_backgammon_is_one_point_for_luck_and_settlement():
    board = [0] * 26
    board[1], board[2] = 1, -15
    config = GameConfig(start_board=tuple(board), match_length=1, is_crawford=True)
    runner = h2h._GameRunner("1ply", "1ply", config, 1.0)
    assert runner.scorer._table(board, 1, "centered")[1, 2] == pytest.approx(1)
    game = runner.play(42)
    assert game["win_type"] == "backgammon"
    assert game["raw_points"] == game["adjusted_points"] == 1


@pytest.mark.parametrize("first_roll", [None, (6, 2), (4, 4)])
@pytest.mark.parametrize("perspective,openers,rolls", [
    ("on_roll", [1, 2, 1, 2, 1], 2),
    ("off_roll", [2, 1, 2, 1, 2], 1),
])
def test_custom_start_places_the_supplied_player_in_the_correct_seat(first_roll, perspective, openers, rolls):
    board = [0] * 26
    board[18], board[24] = 2, -1
    args = dict(games=5, seed=42, workers=2, match_length=1, start_board=board,
                first_roll=first_roll)
    if perspective == "off_roll":
        args["start_board_perspective"] = perspective
    report = h2h.run_head_to_head(**args)
    assert report["rules"]["start_board"] == board
    assert report["rules"]["start_board_perspective"] == perspective
    assert [game["start_player"] for game in report["games"]] == openers
    assert all(game["rolls"] == rolls for game in report["games"])
    assert [game["raw_points"] for game in report["games"]] == [-1, 1, -1, 1, -1]
    assert report["summary"]["raw"]["mean_ppg"] == 0
    assert report["summary"]["win_rates"]["raw"] == {
        "player_a": 0.5, "player_b": 0.5, "player_a_ci95": [0.5, 0.5],
    }
    assert report["summary"]["opening_counts"] == {"player_a": openers.count(1), "player_b": openers.count(2)}
    for game in report["games"]:
        rng = Random(game["seed"])
        assert game["first_roll"] == (list(first_roll) if first_roll else
                                       [rng.randint(1, 6), rng.randint(1, 6)])
    if first_roll:
        assert all(game["luck_points"] == 0 for game in report["games"])


def test_forced_roll_only_skips_first_turn_luck():
    board = [0] * 26
    board[18], board[24] = 1, -1
    config = h2h._game_config(match_length=1, start_board=board, first_roll=(6, 2))
    scorer = h2h._LuckScorer(Reference(), config)
    turn = {"player": 1, "board": [0], "checker_cube_value": 1, "checker_cube_owner": "centered"}
    assert scorer.score({"turns": [dict(turn, dice=[6, 2]), dict(turn, dice=[6, 6])]}) == pytest.approx(0.5)
    assert len(scorer.reference.calls) == 1


@pytest.mark.parametrize("match_length,bot_b,error", [
    (2, "sage", "match length"),
    (0, "xg", "Unknown bot"),
])
def test_unsupported_match_mode_or_bot_is_rejected(match_length, bot_b, error):
    with pytest.raises(ValueError, match=error):
        h2h.run_head_to_head(match_length=match_length, bot_b=bot_b)


def test_forced_roll_requires_a_custom_board():
    with pytest.raises(ValueError, match="first_roll requires an explicit start_board"):
        h2h.run_head_to_head(match_length=1, first_roll=(6, 2))


def test_automatic_worker_count_respects_cpu_and_game_limits(monkeypatch):
    monkeypatch.setattr(h2h, "_available_cpus", lambda: 16)
    assert h2h._worker_count(None, 100) == 16
    assert h2h._worker_count(None, 8) == 8
    assert h2h._worker_count(4, 100) == 4


@pytest.mark.parametrize("match_length", [0, 1])
def test_run_keeps_simulation_payoffs_and_reports_paired_sample_se(monkeypatch, match_length):
    monkeypatch.syspath_prepend(str(Path(h2h.bgbot_cpp.__file__).parent))
    beta = 0.75
    args = dict(player_a="1P", player_b="2ply", games=6, seed=19, beta=beta,
                match_length=match_length)
    result = h2h.run_head_to_head(**args, workers=2)
    serial = h2h.run_head_to_head(**args, workers=1)
    assert result["player_a"]["eval_level"] == "1ply"
    assert result["player_b"]["eval_level"] == "2ply"
    config = GameConfig(match_length=match_length, is_crawford=bool(match_length))
    if match_length:
        assert result["rules"]["match_length"] == 1
        assert result["rules"]["start_scores"] == [0, 0]
        assert result["rules"]["is_crawford"] and not result["rules"]["jacoby"]
    records = result["games"]
    players = tuple(BgBotAnalyzer(eval_level=level, parallel_threads=1) for level in ("1ply", "2ply"))
    score_fields = ("seed", "raw_points", "luck_points", "adjusted_points")
    for record, serial_record in zip(records, serial["games"], strict=True):
        assert [record[key] for key in score_fields] == [serial_record[key] for key in score_fields]
        replay = simulate_game(seed=record["seed"], config=config, players=players)
        sign = 1 if replay["winner"] == 1 else -1
        assert record["raw_points"] == sign * (1 if match_length else replay["points"])
        if match_length:
            assert record["cube_at_end"] == 1 and record["termination"] == "bearoff"
        assert record["adjusted_points"] == pytest.approx(record["raw_points"] - beta * record["luck_points"])
    raw = [record["raw_points"] for record in records]
    luck = [record["luck_points"] for record in records]
    expected = sqrt((variance(raw) + beta**2 * variance(luck) - 2 * beta * covariance(raw, luck)) / len(raw))
    assert result["summary"]["adjusted"]["se_ppg"] == pytest.approx(expected)
    assert list(h2h._game_seeds(19, 7))[:6] == [record["seed"] for record in records]


def test_model_vs_model_stage13_vs_stage11r_replays_exact_models(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(h2h.bgbot_cpp.__file__).parent))
    args = dict(player_a="1P", model_a="stage13", player_b="1P", model_b="stage11r",
                reference_model="stage13", games=4, seed=20261209)
    result = h2h.run_head_to_head(**args, workers=2)
    serial = h2h.run_head_to_head(**args, workers=1)
    assert result["player_a"]["model"] == "stage13"
    assert result["player_b"]["model"] == "stage11r"
    players = (
        BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="1ply", parallel_threads=1),
        BgBotAnalyzer(weights=WeightConfig.from_model("stage11r"), eval_level="1ply", parallel_threads=1),
    )
    for rec, srec in zip(result["games"], serial["games"], strict=True):
        assert rec["raw_points"] == srec["raw_points"]
        assert rec["adjusted_points"] == srec["adjusted_points"]
        replay = simulate_game(seed=rec["seed"], config=GameConfig(), players=players)
        sign = 1 if replay["winner"] == 1 else -1
        assert rec["raw_points"] == sign * replay["points"]


def test_head_to_head_gammonless_and_per_seat_decision_override():
    class Recorder:
        def __init__(self):
            self.calls = []

        def checker_play(self, board, d1, d2, **kw):
            self.calls.append(kw)

        def cube_action(self, board, **kw):
            self.calls.append(kw)

    rec = Recorder()
    h2h._GammonlessDecisions(rec, False).cube_action(STARTING_BOARD, jacoby=False, gammonless=True)
    h2h._GammonlessDecisions(rec, True).checker_play(STARTING_BOARD, 3, 1, jacoby=True)
    assert rec.calls == [{"jacoby": False}, {"jacoby": True, "gammonless": True}]

    r = h2h.run_head_to_head(
        games=4, workers=1, seed=96, gammonless=True, beaver=True,
        model_a="stage13", model_b="stage13", reference_model="stage13",
    )
    assert r["rules"]["gammonless"] and r["rules"]["beaver"] and not r["rules"]["jacoby"]
    for g in r["games"]:
        assert abs(g["raw_points"]) == g["cube_at_end"]
        assert g["win_type"] == "single" and np.isfinite(g["luck_points"])

    r2 = h2h.run_head_to_head(
        games=2, workers=1, seed=7, gammonless=True, gammonless_b=False,
        model_a="stage13", model_b="stage13", reference_model="stage13",
    )
    assert r2["rules"]["gammonless"] and "decides_gammonless" not in r2["player_a"]
    assert r2["player_b"]["decides_gammonless"] is False
    for g in r2["games"]:
        assert abs(g["raw_points"]) == g["cube_at_end"] and g["win_type"] == "single"

    with pytest.raises(ValueError, match="Sage seat"):
        h2h.run_head_to_head(
            games=2, gammonless=True, gammonless_b=False, bot_b="gnubg",
            model_a="stage13", reference_model="stage13",
        )
    with pytest.raises(ValueError, match="Stage 13"):
        h2h.run_head_to_head(games=2, gammonless_a=True, model_a="stage11r")


def test_gnubg_hint_board_parsing():
    # Opening 3-1: 8/5 6/5 from STARTING_BOARD
    post = _hint_board(STARTING_BOARD, "8/5 6/5")
    assert post[8] == STARTING_BOARD[8] - 1
    assert post[6] == STARTING_BOARD[6] - 1
    assert post[5] == 2
    # Hit from bar
    b = list(STARTING_BOARD)
    b[25] = 1
    b[24] = 1
    b[20] = -1
    post_hit = _hint_board(b, "bar/20*")
    assert post_hit[25] == 0 and post_hit[20] == 1 and post_hit[0] == 1
