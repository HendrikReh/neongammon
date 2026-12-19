# SPDX-License-Identifier: MPL-2.0
"""Verify the pure-Python API in a fresh interpreter with no extension."""
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys


def test_pure_python_modules_do_not_import_the_extension(tmp_path):
    from neongammon.weights import WeightConfig

    package = find_spec("neongammon")
    assert package is not None and package.origin is not None
    import_root = Path(package.origin).resolve().parent.parent
    weights_file = Path(WeightConfig.from_model("stage11r").weight_paths_list[1])
    out_file = tmp_path / "copy.weights"
    script = """
import sys

class BlockNativeImport:
    attempted = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "bgbot_cpp":
            self.attempted = True
            raise ModuleNotFoundError("native extension disabled for this test")

sys.path.insert(0, sys.argv[1])
blocker = BlockNativeImport()
sys.meta_path.insert(0, blocker)

import neongammon
path_before = sys.path.copy()
import neongammon._primitives
import neongammon.cube_points
import neongammon.gnubg
import neongammon.xg_compare
import neongammon.xg_file
from neongammon import (
    STARTING_BOARD,
    ThreadBudgetEvent,
    __version__,
    data,
    invert_probs,
    observe_thread_budgets,
    runtime_info,
    settings,
    sl_train,
    text_export,
    validate_board,
    weights,
)
from neongammon.settings import gnubg_path
from neongammon.text_export import export_history_to_txt
from neongammon.weights import WeightConfig

assert isinstance(__version__, str) and len(__version__) >= 5
assert len(STARTING_BOARD) == 26
assert validate_board([0] * 26) == (0,) * 26
assert invert_probs([0.6, 0.2, 0.05, 0.1, 0.01]) == [0.4, 0.1, 0.01, 0.2, 0.05]
assert neongammon.WeightConfig is WeightConfig and callable(gnubg_path)
assert callable(export_history_to_txt)
assert settings is neongammon.settings
assert weights is neongammon.weights
assert text_export is neongammon.text_export
assert data.board_from_gnubg_position_string('A' * 20) == [0] * 26
assert sys.path == path_before

# NumPy weight I/O in sl_train must work without bgbot_cpp.
layers = sl_train.read_weights(sys.argv[2])
sl_train.write_weights(sys.argv[3], *layers)

assert not blocker.attempted and "bgbot_cpp" not in sys.modules
assert "BgBotAnalyzer" in dir(neongammon)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(import_root), str(weights_file), str(out_file)],
        capture_output=True, text=True, timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert out_file.read_bytes() == weights_file.read_bytes()


def test_stale_extension_explains_how_to_load_matching_version():
    import bgbot_cpp
    import neongammon

    paths = [
        str(Path(neongammon.__file__).resolve().parent.parent),
        str(Path(bgbot_cpp.__file__).resolve().parent),
    ]
    script = """
import sys
sys.path[:0] = sys.argv[1:]
import bgbot_cpp
del bgbot_cpp.MONEY_CONTACT_CUBE_LIFE_PIP_SLOPE
from neongammon import BgBotAnalyzer
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, *paths],
        capture_output=True, text=True, timeout=20,
    )
    assert completed.returncode != 0
    assert "ImportError: NeonGammon requires a matching bgbot_cpp extension" in completed.stderr
    assert "MONEY_CONTACT_CUBE_LIFE_PIP_SLOPE" in completed.stderr
    assert "Rebuild" in completed.stderr and "reinstall" in completed.stderr
    assert bgbot_cpp.__file__ in completed.stderr


def test_top_level_exports_route_directly_to_owning_submodules():
    import importlib
    import pytest
    import neongammon
    from neongammon import facade, rollout, strategies

    assert neongammon.BgBotAnalyzer is facade.BgBotAnalyzer
    assert neongammon.create_analyzer is facade.create_analyzer
    assert neongammon.RolloutCancelled is rollout.RolloutCancelled
    assert neongammon.contact_cube_life is strategies.contact_cube_life
    assert neongammon.contact_cube_slope is strategies.contact_cube_slope
    assert neongammon.flip_owner is strategies.flip_owner
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("neongammon.analyzer")
