# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Pure-Python backgammon primitives shared across modules without ``bgbot_cpp``.

Keeping board validation, perspective flips, probability inversion, cube-owner
normalization, cubeless equity, and cube-context normalization here lets
pure-Python modules (``xg_file``, ``xg_compare``, ``data``, ``gnubg``,
``types``, ``cube_points``) remain importable even when the native
``bgbot_cpp`` extension is absent.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from numbers import Integral

VALID_CUBE_OWNERS: frozenset[str] = frozenset(("centered", "player", "opponent"))

MAX_MATCH_LENGTH: int = 25

#: Standard backgammon starting position.
STARTING_BOARD: list[int] = [
    0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5,
    5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0,
]

_FLIP_OWNER_NAME: dict[str, str] = {
    "centered": "centered",
    "player": "opponent",
    "opponent": "player",
}


_INT_ONLY = {int}


def _is_integer(value: object) -> bool:
    """True for ints and NumPy integers, not booleans. Plain ints skip the slow ABC check."""
    return type(value) is int or (isinstance(value, Integral) and not isinstance(value, bool))


def validate_board(board: Iterable[int], *, nonterminal: bool = False) -> tuple[int, ...]:
    """Validate a 26-element backgammon board and return it as a tuple of ints.

    Board layout (mover's perspective):
      - ``board[0]``: opponent checkers on bar (``>= 0``)
      - ``board[1..24]``: points (``> 0`` mover, ``< 0`` opponent)
      - ``board[25]``: mover checkers on bar (``>= 0``)

    Raises ``ValueError`` if ``board`` does not have 26 integer elements
    (booleans rejected; NumPy integer scalars accepted), has negative bar
    counts, has more than 15 checkers for either side, or (when
    ``nonterminal=True``) has 0 checkers remaining for either side.
    """
    try:
        values = tuple(board)
    except TypeError as exc:
        raise ValueError("board must contain 26 integers") from exc
    if len(values) != 26:
        raise ValueError("board must contain 26 integers")
    if set(map(type, values)) != _INT_ONLY:
        if not all(map(_is_integer, values)):
            raise ValueError("board must contain 26 integers")
        values = tuple(map(int, values))
    opp_bar = values[0]
    if opp_bar < 0 or values[25] < 0:
        raise ValueError("invalid checker counts")
    # Points > 0 plus both bars; the opponent's points are the rest of the sum.
    positive = sum([value for value in values if value > 0])
    mover_on_board = positive - opp_bar
    opp_on_board = positive - sum(values) + opp_bar
    if mover_on_board > 15 or opp_on_board > 15:
        raise ValueError("invalid checker counts")
    if nonterminal and (mover_on_board == 0 or opp_on_board == 0):
        raise ValueError("board must be nonterminal")
    return values


def _validate_analysis_board(board: Iterable[int]) -> list[int]:
    """Validate a board for analysis entry points.

    Rejects wrong length, non-integers/booleans, negative bars, > 15 checkers
    for either side, and impossible boards where both sides have 0 checkers.
    Single-side terminal boards are allowed (e.g. resignations and last-checker
    bearoffs in post-move evaluation or rollouts).
    """
    ints = validate_board(board)
    if not any(ints):
        raise ValueError("board cannot have 0 checkers for both sides")
    return list(ints)


def flip_board(board: Sequence[int]) -> list[int]:
    """Flip a 26-element board to the other player's perspective."""
    return [board[25], *(-board[i] for i in range(24, 0, -1)), board[0]]


def invert_probs(probs: Sequence[float]) -> list[float]:
    """Invert probabilities from one player's perspective to the other.

    ``[P(win), P(gw), P(bw), P(gl), P(bl)]`` becomes
    ``[1-P(win), P(gl), P(bl), P(gw), P(bw)]``.
    """
    return [
        1.0 - probs[0],
        probs[3],
        probs[4],
        probs[1],
        probs[2],
    ]


def resolve_owner(cube_owner: object) -> str:
    """Resolve a case-insensitive cube owner name to a canonical string.

    Always raises ``ValueError`` for invalid inputs.
    """
    if isinstance(cube_owner, str):
        normalized = cube_owner.lower()
        if normalized in VALID_CUBE_OWNERS:
            return normalized
    raise ValueError(
        f"Invalid cube owner {cube_owner!r}. Expected centered, player, or opponent."
    )


def flip_owner(cube_owner: object) -> str:
    """Return the canonical cube owner name from the other player's perspective."""
    return _FLIP_OWNER_NAME[resolve_owner(cube_owner)]


def cubeless_equity(probs: Sequence[float]) -> float:
    """Compute cubeless equity from ``[P(win), P(gw), P(bw), P(gl), P(bl)]``."""
    return (
        2.0 * probs[0] - 1.0
        + probs[1] - probs[3]
        + probs[2] - probs[4]
    )


def _validate_away_scores(away1: int, away2: int) -> None:
    """Validate away scores: (0, 0) for money play or both >= 1 for match play."""
    if not (_is_integer(away1) and _is_integer(away2)):
        raise ValueError("Match away scores must be integers")
    a1, a2 = int(away1), int(away2)
    if a1 == 0 and a2 == 0:
        return
    if a1 < 1 or a2 < 1:
        raise ValueError(
            "Match away scores must both be 0 (money game) or both >= 1"
        )


def _validate_cube_limit(cube_value: int, max_cube_value: int) -> None:
    if (
        not _is_integer(cube_value)
        or cube_value < 1
        or (int(cube_value) & (int(cube_value) - 1))
    ):
        raise ValueError("cube_value must be a positive power of two")
    if (
        not _is_integer(max_cube_value)
        or max_cube_value < 0
        or max_cube_value == 1
        or (max_cube_value and int(max_cube_value) & (int(max_cube_value) - 1))
    ):
        raise ValueError("max_cube_value must be 0 or a power of two >= 2")
    if max_cube_value and cube_value > max_cube_value:
        raise ValueError("cube_value exceeds max_cube_value")


def _validate_bool_flag(value: object, name: str) -> bool:
    """Require an explicit ``bool`` flag (rejecting ints, strings, etc.)."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _gammonless_mode(value: bool | str) -> int:
    """Native Gammonless enum. Named policies are for research comparisons."""
    if type(value) is bool:
        return int(value)
    if value == "janowski":
        return 2
    if value == "zero_price":
        return 3
    raise ValueError("gammonless must be a bool, 'janowski' or 'zero_price'")


def _validate_dice(die1: int, die2: int) -> tuple[int, int]:
    """Validate two dice values as integers between 1 and 6 (rejecting booleans)."""
    for name, value in (("die1", die1), ("die2", die2)):
        if not _is_integer(value):
            raise ValueError(f"{name} must be an integer between 1 and 6")
        if not 1 <= int(value) <= 6:
            raise ValueError(f"{name} must be between 1 and 6, got {int(value)}")
    return int(die1), int(die2)


def _validate_crawford_context(
    away1: int,
    away2: int,
    cube_value: int = 1,
    cube_owner: object = "centered",
    is_crawford: bool = False,
) -> None:
    """Enforce authoritative Crawford score and cube invariants.

    When ``is_crawford=True``, the game must be match play (``away1 > 0`` and
    ``away2 > 0``) with at least one player 1-away (``1 in (away1, away2)``),
    and the cube must be centered at 1.
    """
    is_crawford = _validate_bool_flag(is_crawford, "is_crawford")
    if not is_crawford:
        return
    owner = (
        cube_owner.name.lower()
        if hasattr(cube_owner, "name") and isinstance(cube_owner.name, str)
        else resolve_owner(cube_owner)
    )
    if (
        away1 <= 0
        or away2 <= 0
        or 1 not in (away1, away2)
        or cube_value != 1
        or owner != "centered"
    ):
        raise ValueError("invalid Crawford context")


def _normalize_cube_context(
    cube_value: int,
    away1: int = 0,
    away2: int = 0,
    jacoby: bool = True,
    beaver: bool = True,
    max_cube_value: int = 0,
    *,
    cube_owner: object = "centered",
    is_crawford: bool = False,
) -> tuple[bool, bool]:
    """Validate away scores, cube limits, and Crawford invariants, and auto-disable Jacoby/beaver in match play."""
    _validate_away_scores(away1, away2)
    _validate_cube_limit(cube_value, max_cube_value)
    _validate_crawford_context(away1, away2, cube_value, cube_owner, is_crawford)
    jacoby = _validate_bool_flag(jacoby, "jacoby")
    beaver = _validate_bool_flag(beaver, "beaver")
    if away1 > 0:
        return False, False
    return jacoby, beaver
