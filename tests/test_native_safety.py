# SPDX-License-Identifier: MPL-2.0
"""Regression tests for native C++/pybind11 safety and lifetime edges (#118)."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

import bgbot_cpp
from neongammon import STARTING_BOARD, flip_board
from neongammon.weights import bearoff_db_path, default_weights


def _load_base():
    w = default_weights()
    return bgbot_cpp.create_strategy(w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)


def test_non_contiguous_numpy_arrays_match_contiguous():
    b0 = np.asarray(STARTING_BOARD, dtype=np.int32)
    b1 = np.asarray(flip_board(STARTING_BOARD), dtype=np.int32)
    b2 = b0.copy()
    b2[6] -= 1
    b2[5] += 1
    b2[8] -= 1
    b2[5] += 1
    arr = np.stack([b0, b1, b2], axis=0)
    rev = arr[::-1]  # negative row stride, non-C-contiguous
    assert not rev.flags["C_CONTIGUOUS"]
    rev_contig = np.ascontiguousarray(rev)

    for n_inputs in (196, 244):
        got = bgbot_cpp.encode_boards_batch(rev, n_inputs)
        want = bgbot_cpp.encode_boards_batch(rev_contig, n_inputs)
        np.testing.assert_array_equal(got, want)

    np.testing.assert_array_equal(
        bgbot_cpp.classify_game_plans_batch(rev),
        bgbot_cpp.classify_game_plans_batch(rev_contig),
    )
    got_p, got_o = bgbot_cpp.classify_game_plan_pairs_batch(rev)
    want_p, want_o = bgbot_cpp.classify_game_plan_pairs_batch(rev_contig)
    np.testing.assert_array_equal(got_p, want_p)
    np.testing.assert_array_equal(got_o, want_o)


@pytest.mark.parametrize("bad_n_inputs", [0, -1, 245, 512])
def test_encode_boards_batch_rejects_out_of_range_n_inputs(bad_n_inputs):
    arr = np.asarray([STARTING_BOARD], dtype=np.int32)
    with pytest.raises(ValueError, match="n_inputs"):
        bgbot_cpp.encode_boards_batch(arr, bad_n_inputs)


def test_none_strategy_arguments_raise_value_error_not_segfault():
    base = _load_base()
    owner = bgbot_cpp.CubeOwner.CENTERED
    pos_pre = [(list(STARTING_BOARD), 1, owner)]
    pos_post = [(list(STARTING_BOARD), owner)]
    checker_row = [{
        "board": list(STARTING_BOARD), "die1": 3, "die2": 1,
        "cube_value": 1, "cube_owner": owner,
    }]

    with pytest.raises((ValueError, TypeError)):
        bgbot_cpp.NNStrategy(None)
    with pytest.raises((ValueError, TypeError)):
        bgbot_cpp.BearoffStrategy(None, None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.create_multipy_from_base(None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.create_rollout_from_base(None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.cubeful_equity_nply(list(STARTING_BOARD), owner, None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.cubeful_probs_nply(list(STARTING_BOARD), owner, None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.cubeful_probs_and_equity_nply(list(STARTING_BOARD), owner, None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.checker_play_nply(list(STARTING_BOARD), 3, 1, base, None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.batch_checker_play(checker_row, base, None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.batch_cube_action_nply([(list(STARTING_BOARD), bgbot_cpp.CubeInfo())], None, None, 2)
    with pytest.raises((ValueError, TypeError)):
        bgbot_cpp.batch_evaluate_positions(pos_pre, None)
    with pytest.raises((ValueError, TypeError)):
        bgbot_cpp.batch_evaluate_post_move(pos_post, None)

    ss = bgbot_cpp.ScenarioSet()
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.score_benchmarks_multipy(ss, None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.score_benchmarks_rollout(ss, None)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.play_games_multipy_vs_pubeval(None, 1)
    with pytest.raises(ValueError, match="None"):
        bgbot_cpp.score_benchmark_pr_strategy([], None)


def test_multipy_set_bearoff_db_detach_swap_and_lifetime():
    db_path = bearoff_db_path()
    assert db_path is not None
    base = _load_base()
    mp = bgbot_cpp.create_multipy_from_base(base, n_plies=2, parallel_evaluate=False)
    mp.clear_cache()

    # Bearoff post-move board where DB and NN differ noticeably.
    bearoff = [0] * 26
    bearoff[1], bearoff[2], bearoff[24], bearoff[23] = 2, 1, -2, -1

    nn_probs = list(mp.evaluate_board(bearoff, bearoff)["probs"])

    db1 = bgbot_cpp.BearoffDB()
    assert db1.load(db_path)
    db1_ref = weakref.ref(db1)

    bgbot_cpp.multipy_set_bearoff_db(mp, db1)
    db_probs = list(mp.evaluate_board(bearoff, bearoff)["probs"])
    assert db_probs != nn_probs

    # Keep-alive: deleting local db1 reference must keep db1 alive while mp lives.
    del db1
    gc.collect()
    assert db1_ref() is not None
    assert list(mp.evaluate_board(bearoff, bearoff)["probs"]) == db_probs

    # Detaching with None must restore NN evaluation without explicit clear_cache().
    bgbot_cpp.multipy_set_bearoff_db(mp, None)
    detached_probs = list(mp.evaluate_board(bearoff, bearoff)["probs"])
    assert detached_probs == nn_probs

    # Re-attach loaded DB, then swap to an unloaded DB -> must not keep loaded DB.
    db2 = bgbot_cpp.BearoffDB()
    assert db2.load(db_path)
    bgbot_cpp.multipy_set_bearoff_db(mp, db2)
    assert list(mp.evaluate_board(bearoff, bearoff)["probs"]) == db_probs
    db_unloaded = bgbot_cpp.BearoffDB()
    bgbot_cpp.multipy_set_bearoff_db(mp, db_unloaded)
    assert list(mp.evaluate_board(bearoff, bearoff)["probs"]) == nn_probs


def test_rollout_set_bearoff_db_keeps_db_alive():
    base = _load_base()
    ro = bgbot_cpp.create_rollout_from_base(base, n_trials=4, truncation_depth=2, n_threads=1)
    db = bgbot_cpp.BearoffDB()
    db_ref = weakref.ref(db)
    bgbot_cpp.rollout_set_bearoff_db(ro, db)
    del db
    gc.collect()
    assert db_ref() is not None
    del ro
    gc.collect()
    assert db_ref() is None


def test_routed_strategy_small_manifest_and_root_pin_validation(tmp_path):
    race_w = str(tmp_path / "race.weights")
    contact_w = str(tmp_path / "contact.weights")
    bgbot_cpp.NeuralNetwork(4, 196, 0.1, 1).save_weights(race_w)
    bgbot_cpp.NeuralNetwork(4, 244, 0.1, 2).save_weights(contact_w)

    routing = bgbot_cpp.RoutingManifest()
    routing.contact_pairs = [1] * 16
    routed = bgbot_cpp.RoutedStrategy([race_w, contact_w], [4, 4], routing)

    assert routed.select_nn_idx(list(STARTING_BOARD)) == 1
    res = routed.evaluate_board(list(STARTING_BOARD), list(STARTING_BOARD))
    assert len(res["probs"]) == 5

    for bad_slot in (-1, 0, 2, 10):
        with pytest.raises(ValueError, match="non-race network slot"):
            routed.set_root_pinned([bad_slot])

    routed.set_root_pinned([1])
    assert routed.root_pinned() == [1]


@pytest.mark.parametrize("bad_plies", [0, -1, -3])
def test_raw_nply_bindings_reject_non_positive_plies(bad_plies):
    base = _load_base()
    w = default_weights()
    owner = bgbot_cpp.CubeOwner.CENTERED
    board = list(STARTING_BOARD)

    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cubeful_equity_nply(board, owner, base, n_plies=bad_plies)
    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cubeful_probs_nply(board, owner, base, n_plies=bad_plies)
    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cubeful_probs_and_equity_nply(board, owner, base, n_plies=bad_plies)
    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cube_decision_nply_unified(
            board, 1, owner, bad_plies,
            w.strategy_type, w.weight_paths_list, w.hidden_sizes_list,
            strategy=base,
        )
    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cube_decision_nply(board, 1, owner, bad_plies)


def test_cube_late_compat_noop_does_not_affect_rollout():
    base = _load_base()
    owner = bgbot_cpp.CubeOwner.CENTERED
    board = list(STARTING_BOARD)

    r_default = bgbot_cpp.create_rollout_from_base(
        base, n_trials=4, truncation_depth=2, decision_ply=1, n_threads=1, seed=42,
    )
    r_compat = bgbot_cpp.create_rollout_from_base(
        base, n_trials=4, truncation_depth=2, decision_ply=1, n_threads=1, seed=42,
        cube_late=bgbot_cpp.TrialEvalConfig(ply=2),
    )
    assert r_default.cube_decision(board, 1, owner) == r_compat.cube_decision(board, 1, owner)


def test_td_train_releases_gil(tmp_path):
    import threading
    import time

    ticks = 0
    stop = threading.Event()

    def heartbeat():
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.001)

    t = threading.Thread(target=heartbeat)
    t.start()
    try:
        res = bgbot_cpp.td_train(
            n_games=4,
            alpha=0.1,
            n_hidden=8,
            eps=0.1,
            seed=42,
            benchmark_interval=100,
            model_name="td_gil_smoke",
            models_dir=str(tmp_path),
        )
    finally:
        stop.set()
        t.join(timeout=2)

    assert res.games_played == 4
    assert ticks >= 1


def test_supervised_train_validation_and_gil_safety():
    empty_boards = np.zeros((0, 26), dtype=np.int32)
    empty_targets = np.zeros((0, 5), dtype=np.float32)
    boards = np.asarray([STARTING_BOARD, flip_board(STARTING_BOARD)], dtype=np.int32)
    targets = np.asarray(
        [[0.5, 0.1, 0.01, 0.1, 0.01], [0.5, 0.1, 0.01, 0.1, 0.01]], dtype=np.float32
    )

    with pytest.raises(ValueError, match="at least one position"):
        bgbot_cpp.supervised_train(empty_boards, empty_targets, n_hidden=4, epochs=1)
    with pytest.raises(ValueError, match="batch_size"):
        bgbot_cpp.supervised_train(boards, targets, n_hidden=4, epochs=1, batch_size=0)
    with pytest.raises(ValueError, match="print_interval"):
        bgbot_cpp.supervised_train(boards, targets, n_hidden=4, epochs=1, print_interval=0)
    with pytest.raises(ValueError, match="n_hidden"):
        bgbot_cpp.supervised_train(boards, targets, n_hidden=0, epochs=1)

    res = bgbot_cpp.supervised_train(
        boards, targets, n_hidden=4, n_inputs=196, alpha=0.01, epochs=1, batch_size=2, print_interval=1
    )
    assert res["epochs"] == 1
    assert res["total_seconds"] >= 0.0


def test_pybind_input_validation_and_max_cube_cap():
    base = _load_base()
    owner = bgbot_cpp.CubeOwner.CENTERED

    with pytest.raises(ValueError, match="n_hidden"):
        bgbot_cpp.NeuralNetwork(0, 196)
    with pytest.raises(ValueError, match="n_inputs"):
        bgbot_cpp.NeuralNetwork(8, 0)

    with pytest.raises(RuntimeError, match="Failed to load weights"):
        bgbot_cpp.play_games_nn_vs_pubeval("/nonexistent/does_not_exist.weights", n_hidden=8, n_games=1)

    with pytest.raises(ValueError, match="at least 3 elements"):
        bgbot_cpp.batch_evaluate_positions([(list(STARTING_BOARD), 1)], base)
    with pytest.raises(ValueError, match="at least 2 elements"):
        bgbot_cpp.batch_evaluate_post_move([(list(STARTING_BOARD),)], base)

    bad_dice_dec = [{
        "board": list(STARTING_BOARD),
        "dice": [3],
        "candidates": [list(STARTING_BOARD)],
        "rollout_equities": [0.0],
    }]
    with pytest.raises(ValueError, match="dice"):
        bgbot_cpp.score_benchmark_pr_strategy(bad_dice_dec, base)

    bad_eq_dec = [{
        "board": list(STARTING_BOARD),
        "dice": [3, 1],
        "candidates": [list(STARTING_BOARD), list(STARTING_BOARD)],
        "rollout_equities": [0.0],
    }]
    with pytest.raises(ValueError, match="rollout_equities"):
        bgbot_cpp.score_benchmark_pr_strategy(bad_eq_dec, base)

    # Overflow-safe max_cube_value cap (#138): cube=2 cannot double when max_cube_value=3.
    assert bgbot_cpp.can_double_match(0, 0, 2, owner, False, 3) is False
    assert bgbot_cpp.can_double_match(0, 0, 2, owner, False, 4) is True


@pytest.mark.parametrize("bad_board", [
    [0, 16] + [0] * 24,       # > 15 player checkers
    [0, -16] + [0] * 24,      # > 15 opponent checkers
    [-1, 1] + [0] * 24,       # negative opponent bar
    [0, 1] + [0] * 23 + [-1], # negative player bar
    [0] * 25,                 # wrong length
    [0] * 26,                 # both sides have 0 checkers
])
def test_python_api_rejects_illegal_boards(bad_board):
    from neongammon import (
        BgBotAnalyzer,
        batch_checker_play,
        batch_cube_action,
        batch_cube_action_nply,
        batch_evaluate,
        batch_post_move_evaluate,
    )

    analyzer = BgBotAnalyzer(eval_level="1ply")
    with pytest.raises(ValueError):
        analyzer.checker_play(bad_board, 3, 1)
    with pytest.raises(ValueError):
        analyzer.post_move_analytics(bad_board)
    with pytest.raises(ValueError):
        analyzer.cube_action(bad_board)
    with pytest.raises(ValueError):
        analyzer.cube_decision(bad_board)
    with pytest.raises(ValueError):
        analyzer.epc(bad_board)

    analyzer2 = BgBotAnalyzer(eval_level="2ply")
    with pytest.raises(ValueError):
        analyzer2.top_two_promote(bad_board, [])

    with pytest.raises(ValueError):
        batch_evaluate([{"board": bad_board}], n_threads=1)
    with pytest.raises(ValueError):
        batch_post_move_evaluate([{"board": bad_board}], n_threads=1)
    with pytest.raises(ValueError):
        batch_cube_action([{"board": bad_board}], n_threads=1)
    with pytest.raises(ValueError):
        batch_cube_action_nply([{"board": bad_board}], eval_level="1ply", n_threads=1)
    with pytest.raises(ValueError):
        batch_checker_play([{"board": bad_board, "die1": 3, "die2": 1}], n_threads=1)


def test_single_side_terminal_board_allowed_for_post_move_and_rollout():
    """NeonDojo submits valid single-side terminal boards for resignations / bearoffs."""
    from neongammon import BgBotAnalyzer, batch_post_move_evaluate

    # Player has borne off all 15 checkers; opponent still has 1 checker on their 1-pt (index 24).
    terminal_win = [0] * 24 + [-1, 0]

    a1 = BgBotAnalyzer(eval_level="1ply")
    pm1 = a1.post_move_analytics(terminal_win)
    assert pm1.probs.win == pytest.approx(1.0)
    assert pm1.cubeless_equity == pytest.approx(1.0)

    bpm = batch_post_move_evaluate([{"board": terminal_win}], eval_level="1ply", n_threads=1)
    assert len(bpm) == 1
    assert bpm[0].probs.win == pytest.approx(1.0)

    ar = BgBotAnalyzer(eval_level="truncated1", parallel_threads=1)
    pmr = ar.post_move_analytics(terminal_win)
    assert pmr.probs.win == pytest.approx(1.0)


@pytest.mark.parametrize("bad_plies", [7, 8, 31, 64])
def test_cube_decision_nply_unified_rejects_excessive_plies(bad_plies):
    """Issue #143: cube decisions at n_plies >= 7 exceed 128-state stack buffer."""
    base = _load_base()
    w = default_weights()
    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cube_decision_nply_unified(
            list(STARTING_BOARD),
            1,
            bgbot_cpp.CubeOwner.CENTERED,
            bad_plies,
            w.strategy_type,
            w.weight_paths_list,
            w.hidden_sizes_list,
            strategy=base,
        )


@pytest.mark.parametrize("bad_plies", [8, 9, 31, 64])
def test_cubeful_equity_nply_rejects_excessive_plies(bad_plies):
    """Issue #143: cubeful equity at n_plies >= 8 exceeds 128-state stack buffer."""
    base = _load_base()
    owner = bgbot_cpp.CubeOwner.CENTERED
    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cubeful_equity_nply(list(STARTING_BOARD), owner, base, n_plies=bad_plies)
    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cubeful_probs_nply(list(STARTING_BOARD), owner, base, n_plies=bad_plies)
    with pytest.raises(ValueError, match="n_plies"):
        bgbot_cpp.cubeful_probs_and_equity_nply(list(STARTING_BOARD), owner, base, n_plies=bad_plies)


def test_rollout_config_returns_copy_and_cannot_corrupt_cached_dice():
    """Issue #146: RolloutStrategy.config() must return a copy so mutating it cannot SIGSEGV."""
    base = _load_base()
    ro = bgbot_cpp.create_rollout_from_base(
        base, n_trials=36, truncation_depth=2, decision_ply=1, n_threads=1, seed=42,
    )
    r1 = ro.rollout_position(list(STARTING_BOARD))
    assert r1.equity is not None

    cfg = ro.config()
    cfg.n_trials = 10000
    assert ro.config().n_trials == 36

    r2 = ro.rollout_position(list(STARTING_BOARD))
    assert r2.equity == pytest.approx(r1.equity, abs=1e-9)


def test_scenario_validation_rejects_mismatched_lengths_and_bad_dice():
    """Issue #153: ScenarioSet.add and make_scenario validate dice and array sizes."""
    b = list(STARTING_BOARD)
    ss = bgbot_cpp.ScenarioSet()

    with pytest.raises(ValueError, match="ranked_boards"):
        ss.add(b, 3, 1, [b, b], [0.0])
    with pytest.raises(ValueError, match="ranked_boards"):
        bgbot_cpp.make_scenario(b, 3, 1, [b], [0.0, 0.1])

    for d1, d2 in ((0, 1), (1, 0), (7, 2), (2, 7), (-1, 3)):
        with pytest.raises(ValueError, match="dice"):
            ss.add(b, d1, d2, [b], [0.0])
        with pytest.raises(ValueError, match="dice"):
            bgbot_cpp.make_scenario(b, d1, d2, [b], [0.0])


def test_score_benchmark_pr_rejects_non_positive_max_moves():
    """Issue #153: score_benchmark_pr rejects filter.max_moves < 1."""
    base = _load_base()
    with pytest.raises(ValueError, match="max_moves"):
        bgbot_cpp.score_benchmark_pr_strategy([], base, base, filter_max_moves=0)
    with pytest.raises(ValueError, match="max_moves"):
        bgbot_cpp.score_benchmark_pr_strategy([], base, base, filter_max_moves=-1)


def test_td_train_zero_benchmark_interval_does_not_divide_by_zero(tmp_path):
    """Issue #153: benchmark_interval=0 must not trigger % 0 UB."""
    res = bgbot_cpp.td_train(
        n_games=1,
        alpha=0.1,
        n_hidden=4,
        eps=0.1,
        seed=42,
        benchmark_interval=0,
        model_name="td_zero_interval",
        models_dir=str(tmp_path),
    )
    assert res.games_played == 1


