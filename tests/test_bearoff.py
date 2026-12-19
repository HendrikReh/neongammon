# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Tests for the one-sided bearoff database."""

import sys

import bgbot_cpp
import pytest

pytestmark = pytest.mark.usefixtures("stage11r_default")  # exercises bundled stage11r engine

from neongammon import BgBotAnalyzer, batch_cube_action, batch_cube_action_nply
from neongammon.weights import bearoff_db_path

N_POSITIONS = 54264

def load_db():
    d = bgbot_cpp.BearoffDB()
    path = bearoff_db_path()
    assert path is not None, "Bearoff DB file not found"
    assert d.load(path), "Failed to load bearoff DB"
    return d


def test_position_indexing_roundtrip():
    """Every index should roundtrip through index_to_position and position_index."""
    failed = 0
    for idx in range(N_POSITIONS):
        checkers = bgbot_cpp.BearoffDB.index_to_position(idx)
        idx2 = bgbot_cpp.BearoffDB.position_index(checkers)
        if idx != idx2:
            failed += 1
            if failed <= 3:
                print(f"  FAIL: index {idx} -> checkers {checkers} -> index {idx2}")
    assert failed == 0, f"{failed} roundtrip failures"
    print(f"  PASS: All {N_POSITIONS} indices roundtrip correctly")


def test_is_bearoff():
    db = load_db()

    # Valid bearoff
    board = [0, 5, 3, 2, 0, 0, 0, 0,0,0,0,0,0, 0,0,0,0,0,0, -5,-3,-2,0,0,0, 0]
    assert db.is_bearoff(board), "Should be bearoff"

    # Bar checker
    board_bar = [0, 5, 3, 2, 0, 0, 0, 0,0,0,0,0,0, 0,0,0,0,0,0, -5,-3,-2,0,0,0, 1]
    assert not db.is_bearoff(board_bar), "Bar checker should not be bearoff"

    # Outfield checker
    board_out = [0, 4, 3, 2, 0, 0, 0, 1, 0,0,0,0,0, 0,0,0,0,0,0, -5,-3,-2,0,0,0, 0]
    assert not db.is_bearoff(board_out), "Outfield checker should not be bearoff"

    # Starting position
    board_start = [0,-2,0,0,0,0,5, 0,3,0,0,0,-5, 5,0,0,0,-3,0, -5,0,0,0,0,2, 0]
    assert not db.is_bearoff(board_start), "Starting position should not be bearoff"

    # All borne off
    assert db.is_bearoff([0]*26), "Empty board should be bearoff"

    print("  PASS: is_bearoff checks")


def test_one_sided_lookups():
    db = load_db()

    # 1 checker on point 1: mean_rolls = 1.0
    board1 = [0,1,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,-1, 0]
    mean = db.get_mean_rolls(board1, 0)
    assert abs(mean - 1.0) < 0.01, f"Expected mean=1.0, got {mean}"

    # EPC for 1 on pt 1
    epc = db.lookup_epc(board1, 0)
    assert abs(epc - 49/6) < 0.01, f"Expected EPC=8.1667, got {epc}"

    # Terminal: mean_rolls = 0
    mean_t = db.get_mean_rolls([0]*26, 0)
    assert abs(mean_t) < 0.001, f"Expected terminal mean=0, got {mean_t}"

    print("  PASS: one-sided lookups")


@pytest.mark.parametrize(("post_move", "win_weight"), [(True, 78), (False, 91954)])
def test_bearoff_duel_rare_win(post_move, win_weight):
    # After 6/5 2/off with 2-1. The reference counts pairs of finish rolls
    # in the shipped distributions; a tie wins only when the player goes first.
    board = [0] * 26
    board[1:7] = [2, 2, 0, 0, 4, 5]
    board[21:23] = [-1, -3]
    probs = load_db().lookup_probs(board, post_move=post_move)
    assert probs[0] == pytest.approx(win_weight / 65535**2, rel=1e-7, abs=0)


def test_two_sided_probabilities():
    db = load_db()

    # Symmetric: player on roll advantage
    board = [0,5,5,5,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,-5,-5,-5,0, 0]
    probs = db.lookup_probs(board)
    assert probs[0] > 0.5, f"Player on roll should win > 50%, got {probs[0]:.4f}"

    # Massive advantage: 1 on pt 1 vs 15 on opp pt 6
    board2 = [0,1,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, -15,0,0,0,0,0, 0]
    probs2 = db.lookup_probs(board2)
    assert probs2[0] > 0.999, f"Expected P(win) ~1.0, got {probs2[0]:.4f}"
    assert probs2[1] > 0.999, f"Expected P(gw) ~1.0, got {probs2[1]:.4f}"

    # No backgammons
    board3 = [0,3,3,3,3,3,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,-3,-3,-3,-3,-3, 0]
    probs3 = db.lookup_probs(board3)
    assert probs3[2] == 0.0, f"P(bw) should be 0, got {probs3[2]}"
    assert probs3[4] == 0.0, f"P(bl) should be 0, got {probs3[4]}"

    # No gammon loss when player has checkers already off
    board4 = [0,5,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,-15, 0]
    probs4 = db.lookup_probs(board4)
    assert probs4[3] == 0.0, f"P(gl) should be 0 when player has checkers off, got {probs4[3]}"

    # Win prob in range
    board5 = [0,3,2,3,2,3,2, 0,0,0,0,0,0, 0,0,0,0,0,0, -2,-3,-2,-3,-2,-3, 0]
    probs5 = db.lookup_probs(board5)
    assert 0 <= probs5[0] <= 1
    assert 0 <= probs5[1] <= probs5[0]  # gammon_win <= win
    eq = 2*probs5[0] - 1 + probs5[1] - probs5[3]
    assert -2 <= eq <= 2

    print("  PASS: two-sided probabilities")


@pytest.fixture
def one_roll_gammon_save():
    board = [0] * 26
    board[3], board[5], board[6] = 5, 1, 9
    board[24] = -1
    # The last opponent checker comes off on any roll. A legal play saves
    # the gammon on every one of the 36 ordered rolls except double fours.
    return board, 1 / 36


@pytest.mark.parametrize("post_move", [False, True])
def test_db_uses_one_roll_gammon_saving_play(one_roll_gammon_save, post_move):
    board, gammon = one_roll_gammon_save
    if post_move:
        board = [-count for count in reversed(board)]
    probs = load_db().lookup_probs(board, post_move=post_move)
    assert probs == pytest.approx(
        [1, gammon, 0, 0, 0] if post_move else [0, 0, 0, gammon, 0]
    )


@pytest.mark.parametrize("level", ["1ply", "2ply", "4ply", "truncated3"])
def test_cube_action_reports_one_roll_gammon_loss(one_roll_gammon_save, level):
    board, gammon = one_roll_gammon_save
    analyzer = BgBotAnalyzer(eval_level=level, parallel_threads=1)
    result = analyzer.cube_action(
        board, cube_value=2, cube_owner="opponent", max_cube_value=2,
        jacoby=False, beaver=False,
    )
    assert result.probs.gammon_loss == pytest.approx(gammon)
    assert result.cubeless_equity == pytest.approx(-1 - gammon)
    if level != "truncated3":
        assert result.equity_nd == pytest.approx(-1 - gammon)


@pytest.mark.parametrize(
    ("evaluate", "level"), [(batch_cube_action, "1ply"), (batch_cube_action_nply, "2ply")]
)
def test_batch_cube_reports_one_roll_gammon_loss(one_roll_gammon_save, evaluate, level):
    board, gammon = one_roll_gammon_save
    result, = evaluate(
        [dict(board=board, cube_value=2, cube_owner="opponent", max_cube_value=2)],
        eval_level=level, n_threads=1, jacoby=False, beaver=False,
    )
    assert result.probs.gammon_loss == pytest.approx(gammon)
    assert result.cubeless_equity == pytest.approx(-1 - gammon)


def test_analyzer_integration():
    analyzer = BgBotAnalyzer(eval_level="1ply")

    # EPC works
    board = [0,3,3,3,3,3,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,-3,-3,-3,-3,-3, 0]
    epc = analyzer.epc(board, 0)
    assert epc is not None and epc > 0, f"Expected positive EPC, got {epc}"

    # Non-bearoff returns None
    board_start = [0,-2,0,0,0,0,5, 0,3,0,0,0,-5, 5,0,0,0,-3,0, -5,0,0,0,0,2, 0]
    assert analyzer.epc(board_start, 0) is None

    # Disabled
    analyzer_no_db = BgBotAnalyzer(eval_level="1ply", bearoff_db=False)
    assert analyzer_no_db._bearoff_db is None

    print("  PASS: analyzer integration")


def test_4ply_cubeless_matches_db():
    """4-ply cube action cubeless P(win) must exactly match the bearoff DB value."""
    db = load_db()
    board = [0,1,0,0,3,2,2,0,0,0,0,0,0,0,0,0,0,0,0,-4,-1,0,0,-2,-1,0]
    exact_probs = db.lookup_probs(board, post_move=False)
    exact_pwin = exact_probs[0]

    analyzer = BgBotAnalyzer(eval_level='4ply', bearoff_db=True)
    cube = analyzer.cube_action(board, cube_value=1, cube_owner='centered')

    assert cube.probs.win == exact_pwin, (
        f"4-ply P(win) {cube.probs.win:.6f} != DB exact {exact_pwin:.6f}")
    print(f"  PASS: 4-ply P(win) = {cube.probs.win:.6f} matches DB exactly")


def test_roller_pp_cubeless_matches_db():
    """XG Roller++ equivalent cubeless P(win) must exactly match the bearoff DB value."""
    db = load_db()
    board = [0,1,0,0,3,2,2,0,0,0,0,0,0,0,0,0,0,0,0,-4,-1,0,0,-2,-1,0]
    exact_probs = db.lookup_probs(board, post_move=False)
    exact_pwin = exact_probs[0]

    analyzer = BgBotAnalyzer(eval_level='truncated3', bearoff_db=True)
    cube = analyzer.cube_action(board, cube_value=1, cube_owner='centered')

    assert cube.probs.win == exact_pwin, (
        f"Roller++ P(win) {cube.probs.win:.6f} != DB exact {exact_pwin:.6f}")
    print(f"  PASS: Roller++ P(win) = {cube.probs.win:.6f} matches DB exactly")


def test_game_over_post_move_lookup():
    """A board where the mover just bore off the last checker is a certain win.

    Move candidates include game-ending boards, and the cube-aware selection
    paths rank them through lookup_probs(post_move=True). Returning zeros there
    made the rollout engine avoid winning moves entirely.
    """
    db = load_db()

    # Opponent has borne some off: plain win.
    over = [0]*26
    over[20] = -1
    over[24] = -1
    probs = db.lookup_probs(over, post_move=True)
    assert probs[0] == 1.0, f"P(win) should be 1.0 for a just-won board, got {probs[0]}"
    assert probs[1] == 0.0, f"No gammon when opponent has checkers off, got {probs[1]}"

    # Opponent has all 15 on board: gammon win.
    gammon = [0]*26
    gammon[19] = -5
    gammon[20] = -5
    gammon[21] = -5
    probs_g = db.lookup_probs(gammon, post_move=True)
    assert probs_g[0] == 1.0, f"P(win) should be 1.0, got {probs_g[0]}"
    assert probs_g[1] == 1.0, f"P(gw) should be 1.0 vs 15 on board, got {probs_g[1]}"

    print("  PASS: game-over post-move lookups return certain win")


def test_rollout_cube_action_last_roll():
    """2T cube action on a 2-vs-2 checker race must track the exact game tree.

    Board [0,1,...,1(pt6),...,-1(pt20),...,-1(pt24)], cube 2 owned by player:
    exact expectimax gives ND +0.2546 / DT +0.1852 (3-ply and 4-ply match it
    to 4 decimals). When game-over candidates evaluated as certain losses,
    trials avoided bearing off and reported ND +0.66 / DT +1.79. Bands are
    wide (several rollout SEs plus /fp:fast cross-build wobble) but exclude
    the broken values by a large margin.
    """
    board = [0,1,0,0,0,0,1, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,-1,0,0,0,-1, 0]
    analyzer = BgBotAnalyzer(eval_level='truncated2', bearoff_db=True)
    cube = analyzer.cube_action(board, cube_value=2, cube_owner='player')

    assert 0.10 < cube.equity_nd < 0.45, (
        f"2T ND {cube.equity_nd:+.4f} far from exact +0.2546")
    assert -0.15 < cube.equity_dt < 0.60, (
        f"2T DT {cube.equity_dt:+.4f} far from exact +0.1852")
    print(f"  PASS: 2T ND {cube.equity_nd:+.4f} / DT {cube.equity_dt:+.4f} "
          f"(exact +0.2546 / +0.1852)")


def test_bearoff_db_safety_guards(tmp_path):
    """Unloaded DB, out-of-range index, >15 checkers, and corrupt files (#129)."""
    unloaded = bgbot_cpp.BearoffDB()
    valid_board = [0] * 26
    valid_board[1], valid_board[24] = 1, -1
    assert not unloaded.is_loaded()
    assert not unloaded.is_bearoff(valid_board)
    with pytest.raises(RuntimeError):
        unloaded.lookup_probs(valid_board, False)
    with pytest.raises(RuntimeError):
        unloaded.lookup_epc(valid_board, 0)
    with pytest.raises(RuntimeError):
        unloaded.get_mean_rolls(valid_board, 0)

    with pytest.raises(ValueError):
        bgbot_cpp.BearoffDB.index_to_position(N_POSITIONS)
    with pytest.raises(ValueError):
        bgbot_cpp.BearoffDB.position_index([16, 0, 0, 0, 0, 0])

    db = load_db()
    too_many_p = [0] * 26
    too_many_p[1], too_many_p[24] = 16, -1
    assert not db.is_bearoff(too_many_p)
    with pytest.raises(ValueError):
        db.lookup_probs(too_many_p, False)
    with pytest.raises(ValueError):
        db.lookup_epc(too_many_p, 0)
    with pytest.raises(ValueError):
        db.get_mean_rolls(too_many_p, 0)

    too_many_o = [0] * 26
    too_many_o[1], too_many_o[24] = 1, -16
    assert not db.is_bearoff(too_many_o)

    trunc = tmp_path / "truncated.db"
    trunc.write_bytes(b"BEAR\x01\x00\x00\x00")
    assert not db.load(str(trunc))
    assert db.is_loaded()
    assert db.is_bearoff(valid_board)


def test_all_four_terminal_bearoff_outcomes():
    """All 4 terminal bearoff outcomes must return exact probs across post_move=False/True
    and BearoffStrategy.evaluate_probs (#130)."""
    from neongammon.weights import default_weights

    db = load_db()
    w = default_weights()
    base = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    strat = bgbot_cpp.BearoffStrategy(base, db)

    win_single = [0] * 26
    win_single[24] = -5
    win_gammon = [0] * 26
    win_gammon[24] = -15
    loss_single = [0] * 26
    loss_single[1] = 5
    loss_gammon = [0] * 26
    loss_gammon[1] = 15

    cases = [
        ("WIN_SINGLE", win_single, [1.0, 0.0, 0.0, 0.0, 0.0]),
        ("WIN_GAMMON", win_gammon, [1.0, 1.0, 0.0, 0.0, 0.0]),
        ("LOSS_SINGLE", loss_single, [0.0, 0.0, 0.0, 0.0, 0.0]),
        ("LOSS_GAMMON", loss_gammon, [0.0, 0.0, 0.0, 1.0, 0.0]),
    ]
    for name, board, expected in cases:
        assert db.is_bearoff(board), f"{name} must remain valid in is_bearoff"
        for post_move in (False, True):
            got = db.lookup_probs(board, post_move=post_move)
            assert got == pytest.approx(expected), f"{name} post_move={post_move}: {got}"
        got_strat = strat.evaluate_board(board, board)["probs"]
        assert list(got_strat) == pytest.approx(expected), f"{name} BearoffStrategy: {got_strat}"


def test_bearoff_strategy_mixed_entry_roll_uses_db():
    """On a mixed bearoff-entry roll (some legal moves enter bearoff DB, some stay outside),
    BearoffStrategy must evaluate bearoff hits via BearoffDB instead of falling back to raw NN (#132)."""
    from neongammon.weights import default_weights

    db = load_db()
    w = default_weights()
    base = bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    strat = bgbot_cpp.BearoffStrategy(base, db)

    pre_board = [0] * 26
    pre_board[7] = 1
    pre_board[6] = 3
    pre_board[5] = 3
    pre_board[4] = 2
    pre_board[24] = -3
    pre_board[23] = -3
    pre_board[22] = -3
    assert not db.is_bearoff(pre_board)

    cands = bgbot_cpp.possible_moves(pre_board, 2, 1)
    in_db = [db.is_bearoff(c) for c in cands]
    assert any(in_db) and not all(in_db), "test position must produce mixed bearoff/non-bearoff candidates"

    for c in cands:
        got = list(strat.evaluate_board(c, pre_board)["probs"])
        if db.is_bearoff(c):
            assert got == pytest.approx(db.lookup_probs(c, post_move=True), abs=1e-6)
        else:
            assert got == pytest.approx(list(base.evaluate_board(c, pre_board)["probs"]), abs=1e-6)

    # Also verify BgBotAnalyzer 1-ply cubeless checker_play matches exact DB on bearoff candidates.
    az = BgBotAnalyzer(eval_level="1ply", cubeful=False, parallel_threads=1, bearoff_db=True)
    res = az.checker_play(pre_board, 2, 1)
    for m in res.moves:
        b = list(m.board)
        if db.is_bearoff(b):
            exp = db.lookup_probs(b, post_move=True)
            assert [m.probs.win, m.probs.gammon_win, m.probs.backgammon_win,
                    m.probs.gammon_loss, m.probs.backgammon_loss] == pytest.approx(exp, abs=1e-6)


if __name__ == "__main__":
    tests = [
        ("Position indexing roundtrip", test_position_indexing_roundtrip),
        ("is_bearoff", test_is_bearoff),
        ("One-sided lookups", test_one_sided_lookups),
        ("Two-sided probabilities", test_two_sided_probabilities),
        ("Analyzer integration", test_analyzer_integration),
        ("4-ply cubeless matches DB", test_4ply_cubeless_matches_db),
        ("Roller++ cubeless matches DB", test_roller_pp_cubeless_matches_db),
        ("Game-over post-move lookup", test_game_over_post_move_lookup),
        ("Rollout cube action, last-roll race", test_rollout_cube_action_last_roll),
    ]

    passed = 0
    failed = 0
    for name, fn in tests:
        print(f"\n[TEST] {name}")
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
            failed += 1

    print(f"\n{'='*40}")
    print(f"Results: {passed} passed, {failed} failed")
    if failed:
        sys.exit(1)
