# SPDX-License-Identifier: MPL-2.0
"""Batch functions apply the money-game rules (Jacoby, beaver) per position.

They used to turn Jacoby (and, in ``batch_evaluate``, the beaver) off for the
whole batch as soon as one row was a match, so a money position's result
depended on what else was in the batch. The native batch functions already
apply both rules only to money positions (``CubeInfo::jacoby_active`` checks
``is_money()``; the beaver lives on the money paths), so a mixed batch must
give every row exactly what it gives that row alone. Needs no external
benchmark files.
"""


import pytest

from neongammon import (
    STARTING_BOARD, batch_checker_play, batch_evaluate, batch_post_move_evaluate,
    flip_board,
)
from neongammon.batch import batch_cube_action

CONTACT = [0, 0, 0, 0, 2, 2, 4, -2, 2, 0, 2, 0, -2, 3, -1, 0, -1, -2, 0, -2, -3, -2, 0, 0, 0, 0]

# The starting position's Double/Take equity is negative for the doubler, so
# with beavers on it is a Double/Beaver: the row where the beaver flag matters.
MONEY = [
    {"board": STARTING_BOARD, "cube_value": 1, "cube_owner": "centered"},
    {"board": CONTACT, "cube_value": 1, "cube_owner": "centered"},
    {"board": flip_board(CONTACT), "cube_value": 2, "cube_owner": "player"},
]
MATCH = [
    {"board": STARTING_BOARD, "cube_value": 1, "cube_owner": "centered",
     "away1": 5, "away2": 3},
    {"board": CONTACT, "cube_value": 1, "cube_owner": "centered",
     "away1": 1, "away2": 4, "is_crawford": True},
]
DICE = [(3, 1), (6, 2), (5, 5), (4, 2), (6, 6)]


def _with_dice(positions):
    # MATCH alone needs only the first two rolls.
    return [dict(p, die1=d1, die2=d2) for p, (d1, d2) in zip(positions, DICE, strict=False)]


def _pre_roll(r):
    return (r.probs, r.cubeless_equity, r.cubeful_equity, r.equity_nd, r.equity_dt,
            r.equity_dp, r.should_double, r.should_take, r.optimal_action,
            r.is_beaver)


def _post_move(r):
    return (r.cubeless_equity, r.cubeful_equity, r.eval_level)


def _checker(r):
    return [(tuple(m.board), m.equity, m.cubeless_equity, m.equity_diff,
             m.eval_level) for m in r.moves]


APIS = {
    "batch_evaluate": (batch_evaluate, _pre_roll, False),
    "batch_post_move_evaluate": (batch_post_move_evaluate, _post_move, False),
    "batch_checker_play": (batch_checker_play, _checker, True),
}


def _run(api, positions, level, **kw):
    fn, key, _ = APIS[api]
    return [key(r) for r in fn(positions, eval_level=level, n_threads=1, **kw)]


def _inputs(api, positions):
    return _with_dice(positions) if APIS[api][2] else positions


@pytest.mark.parametrize("level", ["1ply", "2ply"])
@pytest.mark.parametrize("api", list(APIS))
def test_mixed_batch_rows_match_the_row_alone(api, level):
    rows = _inputs(api, MONEY + MATCH)
    alone = [_run(api, [p], level)[0] for p in rows]
    assert _run(api, rows, level) == alone
    # The order of the batch does not matter either.
    assert _run(api, rows[::-1], level) == alone[::-1]


@pytest.mark.parametrize("level", ["1ply", "2ply"])
@pytest.mark.parametrize("api", list(APIS))
def test_match_rows_ignore_the_money_rules(api, level):
    """A match row gives the same result whatever jacoby/beaver say, so
    passing the flags through cannot change a match-only batch."""
    rows = _inputs(api, MATCH)
    kw_off = {"jacoby": False}
    if api == "batch_evaluate":
        kw_off["beaver"] = False
    assert _run(api, rows, level) == _run(api, rows, level, **kw_off)


def test_the_beaver_survives_a_mixed_batch():
    money, match = MONEY[0], MATCH[0]
    alone = batch_evaluate([money], n_threads=1)[0]
    assert alone.is_beaver, "fixture: the starting position should be a beaver"
    mixed = batch_evaluate([money, match], n_threads=1)[0]
    assert mixed.is_beaver
    assert mixed.equity_dt == alone.equity_dt
    cube = batch_cube_action([money, match], n_threads=1)[0]
    assert cube.is_beaver and cube.equity_dt == alone.equity_dt


def test_per_row_jacoby_and_beaver_overrides_across_all_batch_apis():
    """All five batch_* APIs honor per-row jacoby/beaver overrides (#135)."""
    from neongammon import batch_cube_action_nply

    # Gammon-heavy centered-cube money position where Jacoby changes cubeful equity:
    # player is bearing off (pts 1..3), opponent still has all 15 checkers far back (pts 10..12).
    gammon_pos = [0] * 26
    gammon_pos[1], gammon_pos[2], gammon_pos[3] = 5, 5, 5
    gammon_pos[10], gammon_pos[11], gammon_pos[12] = -5, -5, -5

    # 1. batch_evaluate: per-row jacoby=False overrides batch jacoby=True
    ref_j_off = batch_evaluate([{"board": gammon_pos}], jacoby=False, n_threads=1)[0]
    ref_j_on = batch_evaluate([{"board": gammon_pos}], jacoby=True, n_threads=1)[0]
    assert ref_j_off.cubeful_equity != ref_j_on.cubeful_equity

    mixed_j = batch_evaluate(
        [
            {"board": gammon_pos, "jacoby": False},
            {"board": gammon_pos, "jacoby": True},
        ],
        jacoby=True,
        n_threads=1,
    )
    assert _pre_roll(mixed_j[0]) == _pre_roll(ref_j_off)
    assert _pre_roll(mixed_j[1]) == _pre_roll(ref_j_on)

    # 2. batch_evaluate & batch_cube_action: per-row beaver=False overrides batch beaver=True
    ref_b_off = batch_evaluate([{"board": STARTING_BOARD}], beaver=False, n_threads=1)[0]
    ref_b_on = batch_evaluate([{"board": STARTING_BOARD}], beaver=True, n_threads=1)[0]
    assert ref_b_on.is_beaver is True
    assert ref_b_off.is_beaver is False

    mixed_b = batch_evaluate(
        [
            {"board": STARTING_BOARD, "beaver": False},
            {"board": STARTING_BOARD, "beaver": True},
        ],
        beaver=True,
        n_threads=1,
    )
    assert _pre_roll(mixed_b[0]) == _pre_roll(ref_b_off)
    assert _pre_roll(mixed_b[1]) == _pre_roll(ref_b_on)

    mixed_ca = batch_cube_action(
        [
            {"board": STARTING_BOARD, "beaver": False},
            {"board": STARTING_BOARD, "beaver": True},
        ],
        beaver=True,
        n_threads=1,
    )
    assert mixed_ca[0].is_beaver is False
    assert mixed_ca[1].is_beaver is True
    assert mixed_ca[0].equity_dt == ref_b_off.equity_dt
    assert mixed_ca[1].equity_dt == ref_b_on.equity_dt

    # 3. batch_post_move_evaluate: per-row jacoby override
    pm_off = batch_post_move_evaluate([{"board": gammon_pos}], jacoby=False, n_threads=1)[0]
    pm_on = batch_post_move_evaluate([{"board": gammon_pos}], jacoby=True, n_threads=1)[0]
    assert pm_off.cubeful_equity != pm_on.cubeful_equity

    mixed_pm = batch_post_move_evaluate(
        [
            {"board": gammon_pos, "jacoby": False},
            {"board": gammon_pos, "jacoby": True},
        ],
        jacoby=True,
        n_threads=1,
    )
    assert _post_move(mixed_pm[0]) == _post_move(pm_off)
    assert _post_move(mixed_pm[1]) == _post_move(pm_on)

    # 4. batch_checker_play: per-row jacoby override
    cp_row = {"board": gammon_pos, "die1": 3, "die2": 1}
    cp_off = batch_checker_play([cp_row], eval_level="1ply", jacoby=False, n_threads=1)[0]
    cp_on = batch_checker_play([cp_row], eval_level="1ply", jacoby=True, n_threads=1)[0]
    assert _checker(cp_off) != _checker(cp_on)

    mixed_cp = batch_checker_play(
        [
            dict(cp_row, jacoby=False),
            dict(cp_row, jacoby=True),
        ],
        eval_level="1ply",
        jacoby=True,
        n_threads=1,
    )
    assert _checker(mixed_cp[0]) == _checker(cp_off)
    assert _checker(mixed_cp[1]) == _checker(cp_on)

    # 5. batch_cube_action_nply: per-row beaver override
    cn_mixed = batch_cube_action_nply(
        [
            {"board": STARTING_BOARD, "beaver": False},
            {"board": STARTING_BOARD, "beaver": True},
        ],
        eval_level="1ply",
        beaver=True,
        n_threads=1,
    )
    assert cn_mixed[0].is_beaver is False
    assert cn_mixed[1].is_beaver is True
