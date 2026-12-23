# SPDX-License-Identifier: MPL-2.0
"""Tests for the scoring that the scripts/benchmark_pr_xg*.py family shares."""

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchmark_common as bc
import benchmark_pr_xg
import xg_batch_common as xbc
from neongammon import flip_board

BOARD_A, BOARD_B, BOARD_C = ([n] + [0] * 25 for n in (1, 2, 3))
CUBE = {"game_plan": "racing", "has_double": True, "has_take": True}


@pytest.mark.parametrize(("nd", "dt", "action", "errors"), [
    (0.5, 0.8, (True, True), [0.0, 0.0]),      # double/take is right
    (0.5, 0.8, (False, True), [0.3, 0.0]),     # missed double
    (0.5, 0.8, (True, False), [0.0, 0.2]),     # wrong pass
    (0.9, 0.7, (True, True), [0.2, 0.0]),      # wrong double
    (0.9, 1.4, (True, True), [0.0, 0.4]),      # wrong take
])
def test_cube_action_errors(nd, dt, action, errors):
    reference = {"equity_nd": nd, "equity_dt": dt, "equity_dp": 1.0}
    scored = bc.score_cube_action(CUBE, reference, *action)
    assert [s["sub"] for s in scored] == ["double", "take"]
    assert [s["error"] for s in scored] == pytest.approx(errors)


def test_cube_action_scores_only_the_decisions_that_count():
    reference = {"equity_nd": 0.5, "equity_dt": 0.8, "equity_dp": 1.0}
    only_take = bc.score_cube_action({**CUBE, "has_double": False}, reference, False, False)
    assert [s["sub"] for s in only_take] == ["take"]
    assert bc.score_cube_action({}, reference, False, False) == []


def test_folder_and_money_cube_scripts_use_the_same_errors():
    """Each script passes its own field names and pick format to the shared function."""
    import export_folder_benchmark_xg
    import export_money_cube_xg
    import score_folder_vs_xg

    nd, dt, dp = 0.5, 0.8, 1.0
    entry = {"equity_nd": nd, "equity_dt": dt, "equity_dp": dp, "should_double_ref": True}
    for double, take, errors in ((True, True, [0.0, 0.0]), (False, False, [0.3, 0.2])):
        pick = {"should_double": double, "should_take": take}
        folder = export_folder_benchmark_xg.score_cube(entry, double, take)
        assert [s["error"] for s in folder] == pytest.approx(errors)
        assert export_money_cube_xg.errors({"nd": nd, "dt": dt, "dp": dp}, True, True, double, take) \
            == pytest.approx(errors)
        assert score_folder_vs_xg.cube_errors(nd, dt, dp, True, True, pick) == pytest.approx(errors)


def test_checker_pick_outside_the_reference():
    equities = bc.reference_equities([{"board": BOARD_A, "equity": 0.3}, {"board": BOARD_B, "equity": 0.1}])
    assert bc.score_checker_pick({}, equities, BOARD_A)["error"] == 0.0
    assert bc.score_checker_pick({}, equities, BOARD_B)["error"] == pytest.approx(0.2)
    assert bc.score_checker_pick({}, equities, BOARD_C) is None
    charged = bc.score_checker_pick({}, equities, BOARD_C, charge_off_book=True)
    assert charged["error"] == pytest.approx(0.2)


def test_xg_reference_uses_rolled_moves_best_first():
    record = {"moves": [{"board": BOARD_A, "equity": 0.9, "eval_level": "3-ply"},
                        {"board": BOARD_B, "equity": 0.1, "eval_level": "rollout"},
                        {"board": BOARD_C, "equity": 0.2, "eval_level": "rollout"}]}
    assert list(xbc.xg_reference_equities(record)) == [tuple(BOARD_C), tuple(BOARD_B)]
    assert next(iter(xbc.xg_reference_equities(record, prefer_rolled=False))) == tuple(BOARD_A)
    assert len(xbc.xg_reference_equities({"moves": record["moves"][:1]})) == 1  # nothing rolled
    assert xbc.xg_reference_equities({"moves": []}) == {}


def test_load_decisions_reads_the_shipped_gzip(tmp_path):
    paths = xbc.BenchmarkPaths(name="t", dataset=tmp_path / "benchmark.json", xg_base_dir=tmp_path,
                               base_pattern="seed_{seed}.xg", staged_name="seed_{seed}.xg",
                               batch_dir=tmp_path, results_dir=tmp_path)
    decisions = [{"key": "a", "tier": "3T"}, {"key": "b", "tier": "rollout"}]
    (tmp_path / "benchmark.json.gz").write_bytes(gzip.compress(json.dumps({"decisions": decisions}).encode()))
    assert xbc.load_decisions(paths) == decisions
    assert xbc.load_decisions(paths, {"rollout"}) == decisions[1:]


def test_score_xg_files_tells_match_games_apart(tmp_path):
    """The same position in two games of a match has two references."""
    board = [0] * 24 + [2, 0]
    moves = [{"board": BOARD_A, "equity": 0.3}, {"board": BOARD_B, "equity": 0.1}]
    decisions = [{"key": f"g{game}", "game_number": game, "kind": "checker", "board": board,
                  "dice": [2, 1], "game_plan": "racing", "tier": bc.TIER_3P, "eval_level": "3-ply",
                  "moves": ranked}
                 for game, ranked in ((1, moves), (2, [{**moves[1], "equity": 0.5}, moves[0]]))]
    (tmp_path / "match_seed_7.json").write_text(json.dumps({"decisions": decisions}))
    (tmp_path / "benchmark.json").write_text(json.dumps({"decisions": decisions}))
    (tmp_path / "match_seed_7.xg").write_bytes(b"")

    def turn(player, before, best):
        return {"player": player, "board_before": before, "dice": [1, 2],
                "checker_analysis": [{"board": best}]}

    games = [(1, [turn("user", board, BOARD_A)]),
             (2, [turn("bot", flip_board(board), BOARD_A), turn("user", BOARD_C, BOARD_A)])]
    result = benchmark_pr_xg.score_xg_files(tmp_path, tmp_path, tmp_path / "benchmark.json",
                                            "match_seed", "matches", lambda data: games)
    assert (result["n_files"], result["n_games"], result["unmatched"]) == (1, 2, 1)
    assert result["n_decisions"] == 2
    assert result["checker_pr"] == pytest.approx(0.2 / 2 * bc.PR_MULTIPLIER)  # only game 2 errs

    with pytest.raises(SystemExit, match="with seed <= 3"):
        benchmark_pr_xg.score_xg_files(tmp_path, tmp_path, tmp_path / "benchmark.json",
                                       "match_seed", "matches", lambda data: games, max_seed=3)
