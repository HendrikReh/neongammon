"""The contact cube life (``CubeInfo.contact_x``, ``contact_x_pip_slope``) and
the analyzer's per-depth money policy (``MONEY_CONTACT_CUBE_LIFE`` and
``MONEY_CONTACT_CUBE_LIFE_PIP_SLOPE``)."""

from unittest.mock import patch

import bgbot_cpp
import pytest

pytestmark = pytest.mark.usefixtures("stage11r_default")  # exercises bundled stage11r engine

import neongammon
from neongammon.strategies import MONEY_CONTACT_CUBE_LIFE, MONEY_CONTACT_CUBE_LIFE_PIP_SLOPE
from neongammon.weights import WeightConfig

# Money benchmark positions (player on roll, centred cube). At 1-ply the
# engine's default cube life doubles CONTACT; at 0.75 it does not.
CONTACT = [0, 0, 0, 0, 2, 2, 4, -2, 2, 0, 2, 0, -2, 3, -1, 0, -1, -2, 0, -2, -3, -2, 0, 0, 0, 0]
RACE = [0, 1, 1, 2, 2, 2, 3, 1, 0, 1, 2, 0, -1, 0, 0, 0, -2, -2, 0, -2, -1, -2, -1, -2, -2, 0]

KEYS = ("equity_nd", "equity_dt", "equity_dp", "should_double", "should_take")


@pytest.fixture(scope="module")
def weights():
    return WeightConfig.default()


def one_ply(weights, board, **kw):
    r = bgbot_cpp.evaluate_cube_decision_unified(
        board, 1, bgbot_cpp.CubeOwner.CENTERED, weights.strategy_type,
        weights.weight_paths_list, weights.hidden_sizes_list,
        jacoby=True, beaver=True, **kw)
    return {k: r[k] for k in KEYS}


def two_ply(weights, board, **kw):
    r = bgbot_cpp.cube_decision_nply_unified(
        board, 1, bgbot_cpp.CubeOwner.CENTERED, 2, weights.strategy_type,
        weights.weight_paths_list, weights.hidden_sizes_list,
        jacoby=True, beaver=True, **kw)
    return {k: r[k] for k in KEYS}


@pytest.mark.parametrize("evaluate", [one_ply, two_ply])
def test_default_contact_x_is_the_engine_default(weights, evaluate):
    # contact_x = 0.68 is cube_efficiency's contact value, so it must change
    # nothing, and -1 (the binding default) must equal leaving it out.
    base = evaluate(weights, CONTACT)
    assert evaluate(weights, CONTACT, contact_x=-1.0) == base
    assert evaluate(weights, CONTACT, contact_x=0.68) == base


@pytest.mark.parametrize("evaluate", [one_ply, two_ply])
def test_contact_x_leaves_races_alone(weights, evaluate):
    assert evaluate(weights, RACE, contact_x=0.95) == evaluate(weights, RACE)
    # cube_x_override, by contrast, does reach races.
    assert evaluate(weights, RACE, cube_x_override=0.95) != evaluate(weights, RACE)


def test_contact_x_changes_the_contact_decision(weights):
    assert one_ply(weights, CONTACT)["should_double"]
    assert not one_ply(weights, CONTACT, contact_x=0.75)["should_double"]


@pytest.mark.parametrize("level,n_plies,binding", [
    ("1ply", 1, "evaluate_cube_decision_unified"),
    ("2ply", 2, "cube_decision_nply_unified"),
    ("3ply", 3, "cube_decision_nply_unified"),
])
def test_analyzer_applies_the_money_policy_only(level, n_plies, binding):
    analyzer = neongammon.BgBotAnalyzer(eval_level=level, parallel_threads=1)
    native = getattr(bgbot_cpp, binding)
    with patch.object(bgbot_cpp, binding, side_effect=native) as evaluate:
        analyzer.cube_action(CONTACT)
        analyzer.cube_action(CONTACT, away1=5, away2=3)
    money, match = evaluate.call_args_list
    assert money.kwargs["contact_x"] == MONEY_CONTACT_CUBE_LIFE.get(n_plies, -1.0)
    assert money.kwargs["contact_x_pip_slope"] == (
        MONEY_CONTACT_CUBE_LIFE_PIP_SLOPE.get(n_plies, 0.0)
        if n_plies in MONEY_CONTACT_CUBE_LIFE else 0.0)
    assert match.kwargs["contact_x"] == -1.0
    assert match.kwargs["contact_x_pip_slope"] == 0.0


def test_batch_one_ply_matches_the_analyzer():
    analyzer = neongammon.BgBotAnalyzer(eval_level="1ply")
    positions = [{"board": CONTACT, "cube_value": 1, "cube_owner": "centered"},
                 {"board": CONTACT, "cube_value": 1, "cube_owner": "centered",
                  "away1": 5, "away2": 3}]
    # One batch for both: the money row keeps Jacoby beside the match row.
    batch = neongammon.batch_evaluate(positions, eval_level="1ply", n_threads=1)
    for pos, b in zip(positions, batch, strict=True):
        a = analyzer.cube_action(CONTACT, away1=pos.get("away1", 0), away2=pos.get("away2", 0))
        assert b.equity_nd == pytest.approx(a.equity_nd, abs=1e-6)
        assert b.equity_dt == pytest.approx(a.equity_dt, abs=1e-6)
        assert b.optimal_action == a.optimal_action


@pytest.mark.parametrize("level", ["1ply", "2ply"])
def test_batch_checker_play_matches_the_analyzer(level):
    analyzer = neongammon.BgBotAnalyzer(eval_level=level, parallel_threads=1)
    a = analyzer.checker_play(CONTACT, 6, 2, cube_value=1, cube_owner="centered")
    b = neongammon.batch_checker_play(
        [{"board": CONTACT, "die1": 6, "die2": 2, "cube_value": 1, "cube_owner": "centered"}],
        eval_level=level, n_threads=1)[0]
    assert list(b.moves[0].board) == list(a.moves[0].board)
    assert b.moves[0].equity == pytest.approx(a.moves[0].equity, abs=1e-5)


def test_one_ply_cubeful_equity_follows_the_cube_life():
    # The depth's cube life reaches checker play too: at 1-ply the best move's
    # cubeful equity is exactly minus the opponent's 1-ply cube analysis.
    # (At 2-ply checker play routes the tree from the pre-move board and the
    # cube analysis does not, so the two differ on this position with or
    # without the cube life; test_checker_cube_symmetry covers N-ply.)
    analyzer = neongammon.BgBotAnalyzer(eval_level="1ply", parallel_threads=1)
    best = analyzer.checker_play(CONTACT, 6, 2, cube_value=1, cube_owner="centered").moves[0]
    opp = analyzer.cube_action(neongammon.flip_board(list(best.board)), cube_value=1,
                               cube_owner="centered")
    assert best.equity == pytest.approx(-opp.optimal_equity, abs=1e-6)


def test_batch_post_move_one_ply_matches_the_analyzer():
    analyzer = neongammon.BgBotAnalyzer(eval_level="1ply")
    post = neongammon.flip_board(CONTACT)
    a = analyzer.post_move_analytics(post, cube_owner="centered")
    b = neongammon.batch_post_move_evaluate([{"board": post, "cube_owner": "centered"}],
                                        eval_level="1ply", n_threads=1)[0]
    assert b.cubeful_equity == pytest.approx(a.cubeful_equity, abs=1e-5)


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply"])
@pytest.mark.parametrize("api,native", [
    (neongammon.batch_evaluate, "batch_evaluate_positions"),
    (neongammon.batch_post_move_evaluate, "batch_evaluate_post_move"),
])
def test_batch_root_janowski_uses_the_one_ply_cube_life(level, api, native):
    # The pre-roll and post-move batch paths apply Janowski at the root at
    # every depth, the construct the 1-ply money value was fitted for
    # (scripts/score_batch_cube_life_xg.py); the native side applies it to
    # money positions only.
    fn = getattr(bgbot_cpp, native)
    with patch.object(bgbot_cpp, native, side_effect=fn) as call:
        api([{"board": CONTACT, "cube_value": 1, "cube_owner": "centered"}],
            eval_level=level, n_threads=1)
    assert call.call_args.kwargs["contact_x"] == MONEY_CONTACT_CUBE_LIFE[1]
    assert call.call_args.kwargs["contact_x_pip_slope"] == MONEY_CONTACT_CUBE_LIFE_PIP_SLOPE[1]


def test_batch_cube_life_changes_money_rows_only():
    money = {"board": CONTACT, "cube_value": 1, "cube_owner": "centered"}
    match = dict(money, away1=5, away2=3)
    with patch.dict(neongammon.strategies.MONEY_CONTACT_CUBE_LIFE, clear=True):
        flat = neongammon.batch_evaluate([money, match], eval_level="2ply", n_threads=1)
    now = neongammon.batch_evaluate([money, match], eval_level="2ply", n_threads=1)
    assert now[0].cubeful_equity != flat[0].cubeful_equity
    assert now[1].cubeful_equity == flat[1].cubeful_equity


# ---------------------------------------------------------------------------
# contact_x_pip_slope
# ---------------------------------------------------------------------------


def test_contact_cube_x_formula():
    # contact_x at 120 average pips, + slope per pip of the average, clamped.
    assert bgbot_cpp.contact_cube_x(0.74, 0.002, 120, 120) == pytest.approx(0.74)
    assert bgbot_cpp.contact_cube_x(0.74, 0.002, 100, 160) == pytest.approx(0.76)
    # The average makes it the same from either side.
    assert (bgbot_cpp.contact_cube_x(0.74, 0.002, 70, 130)
            == bgbot_cpp.contact_cube_x(0.74, 0.002, 130, 70))
    assert bgbot_cpp.contact_cube_x(0.74, 0.01, 10, 10) == pytest.approx(0.5)
    assert bgbot_cpp.contact_cube_x(0.74, 0.01, 200, 200) == pytest.approx(1.0)
    assert bgbot_cpp.contact_cube_x(0.74, 0.0, 10, 10) == pytest.approx(0.74)


@pytest.mark.parametrize("evaluate", [one_ply, two_ply])
def test_zero_slope_is_flat_contact_x(weights, evaluate):
    assert (evaluate(weights, CONTACT, contact_x=0.75, contact_x_pip_slope=0.0)
            == evaluate(weights, CONTACT, contact_x=0.75))
    # Without contact_x the slope has nothing to act on.
    assert evaluate(weights, CONTACT, contact_x_pip_slope=0.003) == evaluate(weights, CONTACT)


@pytest.mark.parametrize("evaluate", [one_ply, two_ply])
def test_slope_leaves_races_alone(weights, evaluate):
    assert (evaluate(weights, RACE, contact_x=0.75, contact_x_pip_slope=0.003)
            == evaluate(weights, RACE))


def test_one_ply_slope_is_flat_x_at_the_positions_pips(weights):
    # A 1-ply cube decision is one Janowski conversion of the position itself,
    # so the slope must equal a flat contact_x at the value it resolves to.
    pp, op = bgbot_cpp.pip_counts(CONTACT)
    x = bgbot_cpp.contact_cube_x(0.70, 0.003, pp, op)
    assert x != pytest.approx(0.70)
    got = one_ply(weights, CONTACT, contact_x=0.70, contact_x_pip_slope=0.003)
    want = one_ply(weights, CONTACT, contact_x=x)
    for k in KEYS:
        assert got[k] == pytest.approx(want[k], abs=1e-6)


def test_two_ply_slope_reaches_the_leaves_and_the_cache_key(weights):
    # At 2-ply each leaf takes the cube life of its own pip count, and the
    # cubeful cache must not serve one slope's values to another.
    flat = two_ply(weights, CONTACT, contact_x=0.75)
    sloped = two_ply(weights, CONTACT, contact_x=0.75, contact_x_pip_slope=0.004)
    assert sloped["equity_nd"] != pytest.approx(flat["equity_nd"], abs=1e-6)
    assert two_ply(weights, CONTACT, contact_x=0.75) == flat
    assert two_ply(weights, CONTACT, contact_x=0.75, contact_x_pip_slope=0.004) == sloped


def test_one_ply_checker_equity_follows_the_sloped_cube_life():
    # With the slope on, the best move's 1-ply cubeful equity is still exactly
    # minus the opponent's 1-ply cube analysis (both take x from the board).
    assert MONEY_CONTACT_CUBE_LIFE_PIP_SLOPE.get(1, 0.0) != 0.0
    analyzer = neongammon.BgBotAnalyzer(eval_level="1ply", parallel_threads=1)
    for d1, d2 in [(6, 2), (5, 5), (4, 1)]:
        best = analyzer.checker_play(CONTACT, d1, d2, cube_value=1,
                                     cube_owner="centered").moves[0]
        opp = analyzer.cube_action(neongammon.flip_board(list(best.board)), cube_value=1,
                                   cube_owner="centered")
        assert best.equity == pytest.approx(-opp.optimal_equity, abs=1e-6)


# ---------------------------------------------------------------------------
# Rollout resolve_cube_x, 2-ply interior contact_x, Move1Cache invalidation (#134)
# ---------------------------------------------------------------------------


def test_rollout_1ply_honors_cube_x_override(weights):
    """1-ply rollout cube_decision must route through resolve_cube_x so cube_x_override
    takes effect (#134)."""
    base = bgbot_cpp.create_strategy(
        weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
    )
    ro = bgbot_cpp.create_rollout_from_base(
        base, n_trials=36, truncation_depth=4, decision_ply=1, n_threads=1, seed=42,
    )
    owner = bgbot_cpp.CubeOwner.CENTERED
    r_low = ro.cube_decision(CONTACT, 1, owner, cube_x_override=0.50)
    r_high = ro.cube_decision(CONTACT, 1, owner, cube_x_override=0.90)

    assert r_low["equity_nd"] != pytest.approx(r_high["equity_nd"], abs=1e-4)
    assert r_low["equity_dt"] != pytest.approx(r_high["equity_dt"], abs=1e-4)


def test_two_ply_interior_picks_match_explicit_cube_x_override(weights):
    """On a contact position where every 1-ply candidate stays contact, flat contact_x
    must match cube_x_override on both leaves and interior 1-ply move picks (#134)."""
    got_contact = bgbot_cpp.cube_decision_nply_unified(
        CONTACT, 1, bgbot_cpp.CubeOwner.CENTERED, 2,
        weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
        jacoby=True, beaver=True, contact_x=0.85, incl_2ply_details=True,
    )
    got_override = bgbot_cpp.cube_decision_nply_unified(
        CONTACT, 1, bgbot_cpp.CubeOwner.CENTERED, 2,
        weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
        jacoby=True, beaver=True, cube_x_override=0.85, incl_2ply_details=True,
    )
    assert got_contact["equity_nd"] == pytest.approx(got_override["equity_nd"], abs=1e-6)
    assert got_contact["equity_dt"] == pytest.approx(got_override["equity_dt"], abs=1e-6)
    for r_c, r_o in zip(got_contact["details"]["nd"], got_override["details"]["nd"], strict=True):
        assert list(r_c["checkers"]) == list(r_o["checkers"])


def test_match_play_move1_double_invalidates_move1_cache(weights):
    """In a match-play rollout where Phase 1 at move_num==1 executes a double/take or pass,
    Move1Cache must not be reused with pre-Phase-1 cube state (#134)."""
    base = bgbot_cpp.create_strategy(
        weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
    )
    # 2-away / 3-away with cube=1 centered: player is behind on a volatile race/contact board,
    # so after move 0 the opponent (3-away) doubles immediately at move_num==1!
    opp_strong = neongammon.flip_board(CONTACT)
    ro_full = bgbot_cpp.create_rollout_from_base(
        base, n_trials=36, truncation_depth=4, decision_ply=1, n_threads=1, seed=42,
        enable_vr=True, cubeful_trial_moves=True, ultra_late_threshold=9999,
    )
    res_1t = ro_full.cube_decision(
        opp_strong, 1, bgbot_cpp.CubeOwner.CENTERED,
        away1=2, away2=3, is_crawford=False, jacoby=False, beaver=False,
    )
    assert abs(res_1t["equity_nd"]) < 5.0
    assert abs(res_1t["equity_dt"]) < 5.0

    # Comparing serial vs multi-threaded rollout on the same move-1-double match position
    # ensures Move1Cache invalidation produces identical deterministic results.
    ro_mt = bgbot_cpp.create_rollout_from_base(
        base, n_trials=36, truncation_depth=4, decision_ply=1, n_threads=4, seed=42,
        enable_vr=True, cubeful_trial_moves=True, ultra_late_threshold=9999,
    )
    res_mt = ro_mt.cube_decision(
        opp_strong, 1, bgbot_cpp.CubeOwner.CENTERED,
        away1=2, away2=3, is_crawford=False, jacoby=False, beaver=False,
    )
    assert res_mt["equity_nd"] == pytest.approx(res_1t["equity_nd"], abs=1e-5)
    assert res_mt["equity_dt"] == pytest.approx(res_1t["equity_dt"], abs=1e-5)


def test_cubeful_equity_nply_ignores_contact_x_in_match_play(weights):
    """Issue #152: resolve_cube_x must enforce cube.is_money(), so match-play
    cubeful_equity_nply with contact_x=0.95 equals contact_x=-1.0 bit-for-bit."""
    base = bgbot_cpp.create_strategy(
        weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
    )
    eq_default = bgbot_cpp.cubeful_equity_nply(
        CONTACT, bgbot_cpp.CubeOwner.CENTERED, base, n_plies=2,
        cube_value=1, away1=7, away2=7, is_crawford=False,
        contact_x=-1.0,
    )
    eq_with_cx = bgbot_cpp.cubeful_equity_nply(
        CONTACT, bgbot_cpp.CubeOwner.CENTERED, base, n_plies=2,
        cube_value=1, away1=7, away2=7, is_crawford=False,
        contact_x=0.95, contact_x_pip_slope=0.002,
    )
    assert eq_with_cx == eq_default

