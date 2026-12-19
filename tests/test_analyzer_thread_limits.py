# SPDX-License-Identifier: MPL-2.0
"""Public checker-play thread budgets with real native evaluation and pools."""
from dataclasses import asdict
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.usefixtures("stage11r_default")  # exercises bundled stage11r engine

from neongammon import BgBotAnalyzer, STARTING_BOARD, observe_thread_budgets


@pytest.fixture(autouse=True)
def controlled_thread_defaults(monkeypatch):
    # Keep expectations independent of the CI host's CPU count/environment.
    monkeypatch.delenv("BGBOT_MULTIPLY_THREADS", raising=False)
    monkeypatch.setattr("neongammon.strategies.os.cpu_count", lambda: 8)


def evaluate(level, threads, *, cubeful=True, match_play=False):
    analyzer = BgBotAnalyzer(eval_level=level, parallel_threads=threads, cubeful=cubeful)
    context = {"away1": 5, "away2": 3} if match_play else {}
    with observe_thread_budgets() as events:
        result = analyzer.checker_play(list(STARTING_BOARD), 3, 1, beaver=False, **context)
    assert result.moves, "The real checker evaluation must produce candidates"
    return events, asdict(result)


@pytest.mark.parametrize("threads", [1, 2, 4])
@pytest.mark.parametrize("match_play", [False, True], ids=["money", "match"])
def test_one_ply_honors_explicit_thread_limit(threads, match_play):
    events, _ = evaluate("1ply", threads, match_play=match_play)
    assert [(e.operation, e.n_threads) for e in events] == [("checker_play_1ply", 1)]


@pytest.mark.parametrize("level", ["2ply", "3ply"])
@pytest.mark.parametrize("threads", [1, 2, 4])
def test_n_ply_explicit_budgets_reach_the_native_routine(level, threads):
    # Cube-aware N-ply checker play spreads its cube-tree calls natively
    # (bgbot_cpp.checker_play_nply) over exactly the analyzer's budget.
    import bgbot_cpp
    with patch.object(bgbot_cpp, "checker_play_nply", wraps=bgbot_cpp.checker_play_nply) as native:
        events, _ = evaluate(level, threads)
    assert [(e.operation, e.n_threads) for e in events] == [("checker_play_nply", threads)]
    assert native.call_args.kwargs["n_threads"] == threads


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_cubeless_one_ply_does_not_add_a_pool(threads):
    events, _ = evaluate("1ply", threads, cubeful=False)
    assert events == []


@pytest.mark.parametrize("match_play", [False, True], ids=["money", "match"])
def test_one_ply_results_do_not_depend_on_thread_budget(match_play):
    outputs = [evaluate("1ply", n, match_play=match_play)[1] for n in (1, 2, 4)]
    assert outputs[0] == outputs[1] == outputs[2]


# ---------------------------------------------------------------------------
# An explicit budget of one runs inline (it used to be raised to two).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ["2ply", "3ply"])
@pytest.mark.parametrize("match_play", [False, True], ids=["money", "match"])
def test_n_ply_budget_of_one_runs_inline(level, match_play):
    events, _ = evaluate(level, 1, match_play=match_play)
    assert [(e.operation, e.n_threads) for e in events] == [("checker_play_nply", 1)]
    assert BgBotAnalyzer(eval_level=level, parallel_threads=1)._analyzer._inner._parallel_threads == 1


@pytest.mark.parametrize("level", ["2ply", "3ply"])
@pytest.mark.parametrize("match_play", [False, True], ids=["money", "match"])
def test_n_ply_results_do_not_depend_on_thread_budget(level, match_play):
    outputs = [evaluate(level, n, match_play=match_play)[1] for n in (1, 2, 4, 0)]
    assert all(o == outputs[0] for o in outputs)


def test_n_ply_cube_action_does_not_depend_on_thread_budget():
    board = [0, 0, 0, 0, 2, 2, 4, -2, 2, 0, 2, 0, -2, 3, -1, 0, -1, -2, 0, -2, -3, -2, 0, 0, 0, 0]
    out = [asdict(BgBotAnalyzer(eval_level="3ply", parallel_threads=n).cube_action(board))
           for n in (1, 2, 4)]
    assert out[0] == out[1] == out[2]


@pytest.mark.parametrize(
    "requested,env,expected",
    [
        (1, "6", 1),
        (3, "6", 3),
        (0, None, 8),
        (0, "1", 1),
        (0, "invalid", 8),
        (0, "0", 8),
        (0, "-2", 8),
    ],
)
def test_truncated2_checker_prefilter_uses_rollout_budget(monkeypatch, requested, env, expected):
    import bgbot_cpp

    if env is not None:
        monkeypatch.setenv("BGBOT_MULTIPLY_THREADS", env)
    with patch.object(
        bgbot_cpp, "create_multipy_from_base", wraps=bgbot_cpp.create_multipy_from_base
    ) as prefilter:
        BgBotAnalyzer(eval_level="truncated2", parallel_threads=requested)
    assert prefilter.call_args.kwargs["parallel_threads"] == expected


@pytest.mark.parametrize("level", ["1ply", "2ply", "truncated1", "rollout"])
def test_analyzer_rejects_negative_parallel_threads(level):
    with pytest.raises(ValueError, match="parallel_threads"):
        BgBotAnalyzer(eval_level=level, parallel_threads=-1)


def test_batch_functions_reject_negative_n_threads():
    from neongammon import (
        batch_checker_play,
        batch_cube_action,
        batch_cube_action_nply,
        batch_evaluate,
        batch_post_move_evaluate,
    )

    for fn in (
        batch_evaluate,
        batch_post_move_evaluate,
        batch_cube_action,
        batch_cube_action_nply,
        batch_checker_play,
    ):
        with pytest.raises(ValueError, match="n_threads"):
            fn([], eval_level="1ply", n_threads=-1)


def test_resolved_thread_budget_maps_zero_to_host_cpu_count():
    from neongammon.strategies import _resolved_thread_budget

    assert _resolved_thread_budget(0) == 8
    assert _resolved_thread_budget(3) == 3
