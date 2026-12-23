# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Hendrik Reh
"""The repository root, and imports from this checkout.

Importing this module puts the checkout's ``python/`` and ``build/`` first on
``sys.path``, so import it before ``neongammon`` or ``bgbot_cpp``. Entries that
are already there, for example from ``PYTHONPATH``, keep their place.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

for _path in (PROJECT_ROOT / "python", PROJECT_ROOT / "build"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
