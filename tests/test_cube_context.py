# SPDX-License-Identifier: MPL-2.0
"""The shared cube-context validation gives the same answer in every analysis call."""

from __future__ import annotations

from dataclasses import fields
from functools import partial

import bgbot_cpp
import pytest

from neongammon import (
    STARTING_BOARD,
    BatchModels,
    BgBotAnalyzer,
    CubeDecisionResult,
    WeightConfig,
    batch_checker_play,
    batch_cube_action,
    batch_cube_action_nply,
    batch_evaluate,
    batch_post_move_evaluate,
    observe_thread_budgets,
)
from neongammon import _cube_context as cc
from neongammon import batch as batch_module

BOARD = list(STARTING_BOARD)
OWNER = bgbot_cpp.CubeOwner
BATCH = (batch_evaluate, batch_cube_action, batch_post_move_evaluate, batch_checker_play, batch_cube_action_nply)

BAD_SETTINGS = [
    ({"cube_value": 3}, "cube_value must be a positive power of two"),
    ({"cube_value": True}, "cube_value must be a positive power of two"),
    ({"cube_owner": "nobody"}, "Invalid cube owner 'nobody'"),
    ({"away1": 3}, "Match away scores must both be 0"),
    ({"is_crawford": True}, "invalid Crawford context"),
    ({"is_crawford": True, "away1": 1, "away2": 3, "cube_owner": "player"}, "invalid Crawford context"),
    ({"is_crawford": 1}, "is_crawford must be a bool"),
    ({"jacoby": 1}, "jacoby must be a bool, got int"),
    ({"beaver": None}, "beaver must be a bool, got NoneType"),
    ({"max_cube_value": 1}, "max_cube_value must be 0 or a power of two >= 2"),
    ({"max_cube_value": 2, "cube_value": 4}, "cube_value exceeds max_cube_value"),
]


@pytest.fixture(scope="module", params=["stage13", "stage11r"])
def models(request):
    return BatchModels(WeightConfig.from_model(request.param))


@pytest.fixture(scope="module")
def analyzer(models):
    return BgBotAnalyzer(models=models, eval_level="1ply", parallel_threads=1)


def _calls(analyzer, models, settings):
    row = dict(board=BOARD, die1=3, die2=1, **settings)
    for name in ("cube_action", "cube_decision", "post_move_analytics"):
        yield name, partial(getattr(analyzer, name), BOARD, **settings)
    yield "checker_play", lambda: analyzer.checker_play(BOARD, 3, 1, **settings)
    for fn in BATCH:
        yield fn.__name__, lambda f=fn: f([row], eval_level="1ply", models=models)


@pytest.mark.parametrize(("settings", "message"), BAD_SETTINGS)
def test_every_call_rejects_the_same_settings(analyzer, models, settings, message):
    for name, call in _calls(analyzer, models, settings):
        with pytest.raises(ValueError) as error:
            call()
        assert message in str(error.value), name


@pytest.mark.parametrize("settings", [
    {"gammonless": True, "away1": 3, "away2": 5}, {"gammonless": "other"}, {"gammonless": True},
])
def test_every_call_applies_the_same_gammonless_rules(analyzer, models, settings):
    stage13 = models.weights.strategy_type == "direct_cubeful"
    message = ("requires Stage 13 unlimited play" if not stage13 else
               "requires unlimited play" if "away1" in settings else
               "gammonless must be a bool" if settings["gammonless"] == "other" else None)
    for name, call in _calls(analyzer, models, settings):
        if message is None:
            call()
            continue
        with pytest.raises(ValueError, match=message):
            call()
            pytest.fail(name)


def test_context_resolves_owner_and_money_rules():
    money = cc.cube_context(2, "Player", max_cube_value=8)
    assert money == (2, OWNER.PLAYER, 0, 0, False, True, True, 8, 0) and not money.is_match
    match = cc.cube_context(away1=3, away2=5)
    assert match.is_match and not match.jacoby and not match.beaver
    gammonless = cc.cube_context(gammonless="janowski")
    assert gammonless.gammonless == 2 and not gammonless.jacoby and gammonless.beaver
    assert "gammonless" not in gammonless.kwargs() and gammonless.kwargs()["beaver"] is True


def test_context_flips_owner_and_score_only():
    ctx = cc.cube_context(2, OWNER.PLAYER, 3, 5, max_cube_value=4)
    flipped = ctx.flipped()
    assert flipped == ctx._replace(cube_owner=OWNER.OPPONENT, away1=5, away2=3)
    assert flipped.flipped() == ctx
    assert cc.cube_context().flipped() == cc.cube_context()


@pytest.mark.parametrize(("keys", "calls"), [
    ([None, None], [((False, False), [0, 1])]),
    ([None, (True, False), None], [((True, False), [0, 1, 2])]),
    ([(True, True), None, (False, True), (True, True)], [((True, True), [0, 1, 3]), ((False, True), [2])]),
])
def test_rule_groups_keep_match_rows_with_the_first_money_group(keys, calls):
    seen = []

    def run(items, jacoby, beaver):
        seen.append(((jacoby, beaver), items))
        return [f"r{i}" for i in items]

    items = list(range(len(keys)))
    assert batch_module._run_by_rules(items, keys, run) == [f"r{i}" for i in items]
    assert seen == calls


def test_beaver_flags_do_not_split_a_post_move_batch(monkeypatch):
    models = BatchModels(WeightConfig.from_model("stage11r"))
    rows = [dict(board=BOARD, beaver=b) for b in (True, False, True)]
    native, calls = bgbot_cpp.batch_evaluate_post_move, []
    monkeypatch.setattr(bgbot_cpp, "batch_evaluate_post_move",
                        lambda *a, **k: calls.append(len(a[0])) or native(*a, **k))
    assert len(batch_post_move_evaluate(rows, models=models)) == 3
    assert calls == [3]


def test_stage13_cube_decision_is_cube_action_without_the_other_fields():
    analyzer = BgBotAnalyzer(eval_level="2ply", parallel_threads=1)
    settings = dict(cube_value=2, cube_owner="player", away1=5, away2=4)
    with observe_thread_budgets() as events:
        decision = analyzer.cube_decision(BOARD, **settings)
    assert len(events) == 1 and type(decision) is CubeDecisionResult
    action = analyzer.cube_action(BOARD, **settings)
    for field in fields(CubeDecisionResult):
        assert getattr(decision, field.name) == getattr(action, field.name), field.name


@pytest.mark.parametrize("value", [None, 0, ""])
def test_record_paths_accepts_only_bools_and_names_for_gammonless(value):
    analyzer = BgBotAnalyzer(eval_level="rollout", n_trials=36, parallel_threads=1)
    with pytest.raises(ValueError, match="gammonless must be a bool"):
        analyzer.record_paths(BOARD, gammonless=value)
