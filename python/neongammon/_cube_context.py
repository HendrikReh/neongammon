# SPDX-License-Identifier: MPL-2.0
"""The cube, score and rule settings of one position, validated in one place."""

from __future__ import annotations

from typing import Any, NamedTuple

from ._primitives import _gammonless_mode, _normalize_cube_context
from .strategies import flip_owner, resolve_owner


class CubeContext(NamedTuple):
    """Settings checked by :func:`cube_context`.

    The field names are the argument names of the analysis functions and the
    keys of the native batch requests. The money rules are already resolved:
    ``jacoby`` and ``beaver`` are False in match play, and ``jacoby`` is False
    when ``gammonless`` (the native mode number) is not 0.
    """

    cube_value: int
    cube_owner: Any  # bgbot_cpp.CubeOwner
    away1: int
    away2: int
    is_crawford: bool
    jacoby: bool
    beaver: bool
    max_cube_value: int
    gammonless: int

    @property
    def is_match(self) -> bool:
        return self.away1 > 0

    def flipped(self) -> CubeContext:
        """The same settings from the other player's perspective."""
        value, owner, away1, away2, *rules = self
        return CubeContext(value, flip_owner(owner), away2, away1, *rules)

    def kwargs(self) -> dict[str, Any]:
        """Keyword arguments for an analyzer call: every field except ``gammonless``."""
        kwargs = self._asdict()
        del kwargs["gammonless"]
        return kwargs


def cube_context(
    cube_value: int = 1,
    cube_owner: object = "centered",
    away1: int = 0,
    away2: int = 0,
    is_crawford: bool = False,
    jacoby: bool = True,
    beaver: bool = True,
    max_cube_value: int = 0,
    gammonless: bool | str = False,
) -> CubeContext:
    """Validate the settings of one position. Raises ``ValueError``."""
    owner = resolve_owner(cube_owner)
    jacoby, beaver = _normalize_cube_context(
        cube_value, away1, away2, jacoby, beaver, max_cube_value,
        cube_owner=owner, is_crawford=is_crawford,
    )
    mode = 0
    if gammonless is not False:
        mode = _gammonless_mode(gammonless)
    if mode:
        if away1 > 0:
            raise ValueError("gammonless requires unlimited play")
        jacoby = False
    return CubeContext(cube_value, owner, away1, away2, is_crawford, jacoby, beaver, max_cube_value, mode)
