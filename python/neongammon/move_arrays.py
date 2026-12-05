# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Compact legal move arrays backed by ``bgbot_cpp.possible_moves_all``."""

from ._native import load_native
from ._primitives import validate_board

bgbot_cpp = load_native()

ROLLS = tuple((first, second) for first in range(1, 7) for second in range(first, 7))


def possible_moves_all(board):
    """Return ``(boards, masks)`` for all 21 rolls in the mover's perspective.

    ``boards`` is a contiguous ``int8`` array of shape ``(N, 26)``; ``masks``
    is contiguous ``uint32`` of shape ``(N,)``. Bit k indicates legality under
    ``ROLLS[k]``. Rows preserve first occurrence while iterating those rolls
    and each roll's existing sorted native move list. A blocked roll includes
    the unchanged board. Each result owns its storage and is independently
    writable. This function performs no evaluation and uses no model weights.
    """
    return bgbot_cpp.possible_moves_all(validate_board(board))
