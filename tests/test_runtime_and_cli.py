# SPDX-License-Identifier: MPL-2.0
"""Tests for runtime_info, thread-budget observer, __version__, lazy routing, ABI check, and CLI (#119, #120)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys

import pytest

import neongammon as ng
from neongammon import (
    BgBotAnalyzer,
    STARTING_BOARD,
    ThreadBudgetEvent,
    observe_thread_budgets,
    runtime_info,
)


def _import_root() -> Path:
    package = find_spec("neongammon")
    assert package is not None and package.origin is not None
    return Path(package.origin).resolve().parent.parent


def _run_isolated(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("bad_abi", [2, 999])
def test_abi_version_mismatch_produces_actionable_error_everywhere(bad_abi):
    import bgbot_cpp

    assert bgbot_cpp.ABI_VERSION == 5

    paths = [
        str(_import_root()),
        str(Path(bgbot_cpp.__file__).resolve().parent),
    ]
    for target_call in (
        "from neongammon._native import load_native; load_native()",
        "from neongammon import BgBotAnalyzer",
        "from neongammon.matchinfo import take_points_dead_cube; take_points_dead_cube(5, 3)",
        "from neongammon.matchinfo import gammon_prices; gammon_prices(5, 3)",
        "from neongammon.cube_points import cube_action_points; cube_action_points((0.5, 0.1, 0.01, 0.1, 0.01), 'centered', 1, 5, 3)",
        "import neongammon.move_arrays",
    ):
        script = f"""
import sys
sys.path[:0] = sys.argv[1:]
import bgbot_cpp
bgbot_cpp.ABI_VERSION = {bad_abi}
{target_call}
"""
        completed = _run_isolated(script, *paths)
        assert completed.returncode != 0, (bad_abi, target_call)
        assert "ImportError: NeonGammon requires a matching bgbot_cpp extension" in completed.stderr
        assert f"ABI_VERSION={bad_abi}, expected {bgbot_cpp.ABI_VERSION}" in completed.stderr
        assert "Rebuild" in completed.stderr and "reinstall" in completed.stderr


def test_runtime_info_contract_and_json_serializability():
    info = runtime_info()
    # Must be JSON-serializable cleanly.
    encoded = json.dumps(info)
    decoded = json.loads(encoded)
    assert decoded["version"] == ng.__version__
    assert decoded["native_available"] is True
    assert decoded["abi_version"] == decoded["expected_abi_version"] >= 1
    assert isinstance(decoded["accelerate_enabled"], bool)
    assert decoded["production_model"] == ng.PRODUCTION_MODEL
    assert decoded["available_models"] == sorted(ng.MODELS)
    assert set(decoded["available_models"]) <= set(decoded["models"])
    assert decoded["max_away"] == 25
    assert set(decoded["fixed_depth_levels"]) == {"1ply", "2ply", "3ply", "4ply"}


@pytest.mark.parametrize(("level", "options", "expected"), [
    ("1ply", {}, ("cube_decision_1ply", 1, 1, True)),
    ("2ply", {}, ("cube_decision_nply", 3, 2, True)),
    ("truncated1", {}, ("rollout_evaluate", 3, None, True)),
    ("rollout", {"n_trials": 36, "truncation_depth": 2}, ("rollout_evaluate", 3, None, True)),
])
def test_observe_thread_budgets_covers_stage13_post_move_analytics(level, options, expected):
    analyzer = BgBotAnalyzer(eval_level=level, parallel_threads=3, **options)
    for call in (analyzer.post_move_analytics, analyzer.cube_action):
        with observe_thread_budgets() as events:
            call(list(STARTING_BOARD))
        assert events == [ThreadBudgetEvent(*expected)], call


def test_observe_thread_budgets_covers_stage13_record_paths():
    analyzer = BgBotAnalyzer(eval_level="rollout", n_trials=36, parallel_threads=3)
    with observe_thread_budgets() as events:
        analyzer.record_paths(list(STARTING_BOARD))
    assert events == [ThreadBudgetEvent("rollout_evaluate", 3, None, True)]


def test_observe_thread_budgets_covers_cubeful_and_cubeless_multipy():
    # 1. Cubeful 2-ply checker play -> checker_play_nply
    cf2 = BgBotAnalyzer(eval_level="2ply", cubeful=True, parallel_threads=2)
    with observe_thread_budgets() as cf_events:
        res_cf = cf2.checker_play(list(STARTING_BOARD), 3, 1, beaver=False)
    assert res_cf.moves
    assert any(
        e.operation == "checker_play_nply" and e.n_threads == 2 and e.plies == 2 and e.cubeful is True
        for e in cf_events
    ), cf_events

    # 2. Cubeless 2-ply checker play (Stage 11R) -> multipy_evaluate (MultiPlyStrategy native budget!)
    s11r = ng.WeightConfig.from_model("stage11r")
    cl2 = BgBotAnalyzer(weights=s11r, eval_level="2ply", cubeful=False, parallel_threads=2)
    with observe_thread_budgets() as cl_events:
        res_cl = cl2.checker_play(list(STARTING_BOARD), 3, 1, beaver=False)
    assert res_cl.moves
    assert cl_events and all(isinstance(e, ThreadBudgetEvent) for e in cl_events)
    assert any(
        e.operation == "multipy_evaluate" and 1 <= e.n_threads <= 2 and e.plies == 2 and e.cubeful is False
        for e in cl_events
    ), cl_events

    # 3. Cubeless 2-ply with parallel_threads=1 reports budget 1.
    cl2_serial = BgBotAnalyzer(weights=s11r, eval_level="2ply", cubeful=False, parallel_threads=1)
    with observe_thread_budgets() as serial_events:
        cl2_serial.checker_play(list(STARTING_BOARD), 3, 1, beaver=False)
    assert serial_events and all(e.n_threads == 1 for e in serial_events)

    # 4. Cubeful 1-ply checker play -> checker_play_1ply with n_threads=1
    cf1 = BgBotAnalyzer(eval_level="1ply", cubeful=True, parallel_threads=4)
    with observe_thread_budgets() as cf1_events:
        cf1.checker_play(list(STARTING_BOARD), 3, 1, beaver=False)
    assert any(e.operation == "checker_play_1ply" and e.n_threads == 1 for e in cf1_events)

    # 5. Cube action at 2-ply -> cube_decision_nply
    with observe_thread_budgets() as cube_events:
        cf2.cube_action(list(STARTING_BOARD), beaver=False)
    assert any(e.operation == "cube_decision_nply" and e.n_threads == 2 for e in cube_events)

    # 6. Nested observers + real-time callback + per-thread isolation.
    streamed = []
    with observe_thread_budgets(streamed.append) as outer:
        with observe_thread_budgets() as inner:
            cf2.cube_action(list(STARTING_BOARD), beaver=False)
    assert len(outer) == len(inner) == len(streamed) >= 1

    # Thread isolation: concurrent observers do not leak into each other.
    def _worker(threads: int):
        an = BgBotAnalyzer(eval_level="2ply", cubeful=True, parallel_threads=threads)
        with observe_thread_budgets() as evs:
            an.checker_play(list(STARTING_BOARD), 3, 1, beaver=False)
        return [e.n_threads for e in evs if e.operation == "checker_play_nply"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        r1, r2 = list(pool.map(_worker, [1, 3]))
    assert r1 == [1] and r2 == [3]


@pytest.mark.parametrize(
    "level,kwargs",
    [
        ("truncated1", {"n_trials": 36}),
        ("truncated1", {"prefilter_threshold": 0.1}),
        ("truncated2", {"n_trials": 1296}),
        ("truncated2", {"truncation_depth": 5}),
        ("truncated2", {"decision_ply": 1}),
        ("truncated2", {"filter_max_moves": 3}),
        ("truncated3", {"late_ply": 1}),
        ("truncated3", {"target_se": 0.01}),
        ("1ply", {"n_trials": 72}),
        ("2ply", {"truncation_depth": 5}),
    ],
)
def test_fixed_presets_reject_ignored_rollout_kwargs(level, kwargs):
    with pytest.raises(ValueError, match="eval_level='rollout'"):
        BgBotAnalyzer(eval_level=level, **kwargs)


def test_fixed_presets_still_accept_honored_kwargs():
    # truncated2 honors seed, parallel_threads, prefilter_threshold, cubeful_trial_moves on stage11r.
    an = BgBotAnalyzer(
        weights=ng.WeightConfig.from_model("stage11r"),
        eval_level="truncated2",
        parallel_threads=1,
        seed=7,
        prefilter_threshold=0.2,
        cubeful_trial_moves=False,
    )
    assert an._prefilter_threshold == 0.2
    # Fixed depth levels keep backward-compatible filter/seed kwargs used by probes.
    an2 = BgBotAnalyzer(
        eval_level="2ply",
        parallel_threads=1,
        filter_max_moves=1,
        filter_threshold=0.001,
        seed=42,
    )
    assert an2._eval_level == "2ply"


def test_cli_info_probe_and_eval():
    import bgbot_cpp

    env_paths = f"{Path(bgbot_cpp.__file__).resolve().parent}:{_import_root()}"
    env = {"PYTHONPATH": env_paths}

    def run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "neongammon", *cli_args],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )

    version_proc = run_cli("--version")
    assert version_proc.returncode == 0, version_proc.stderr
    assert ng.__version__ in version_proc.stdout

    info_proc = run_cli("info", "--json")
    assert info_proc.returncode == 0, info_proc.stderr
    info_json = json.loads(info_proc.stdout)
    assert info_json["version"] == ng.__version__
    assert info_json["native_available"] is True
    assert info_json["available_models"] == sorted(ng.MODELS)

    info_text = run_cli("info")
    assert info_text.returncode == 0, info_text.stderr
    assert "available:" in info_text.stdout

    probe_proc = run_cli("probe", "--level", "2ply", "--threads", "2", "--json")
    assert probe_proc.returncode == 0, probe_proc.stderr
    probe_json = json.loads(probe_proc.stdout)
    assert probe_json["ok"] is True
    assert probe_json["observed_thread_budgets"]

    eval_cube = run_cli("eval", "--level", "1ply", "--json")
    assert eval_cube.returncode == 0, eval_cube.stderr
    cube_json = json.loads(eval_cube.stdout)
    assert cube_json["optimal_action"] == "No Double"

    eval_checker = run_cli(
        "eval", "--gnubg-id", "4HPwATDgc/ABMA", "--dice", "3", "1", "--level", "1ply", "--top", "3", "--json"
    )
    assert eval_checker.returncode == 0, eval_checker.stderr
    checker_json = json.loads(eval_checker.stdout)
    assert checker_json["board"] == STARTING_BOARD
    assert len(checker_json["moves"]) == 3
    assert checker_json["moves"][0]["move"] == "8/5 6/5"
    assert all(isinstance(m["move"], str) and m["move"] for m in checker_json["moves"])

    eval_checker_text = run_cli(
        "eval", "--gnubg-id", "4HPwATDgc/ABMA", "--dice", "3", "1", "--level", "1ply", "--top", "3"
    )
    assert eval_checker_text.returncode == 0, eval_checker_text.stderr
    assert "8/5 6/5" in eval_checker_text.stdout

    eval_cubeless_checker = run_cli(
        "eval", "--model", "stage11r", "--dice", "3", "1", "--level", "1ply", "--cubeless", "--top", "2", "--json"
    )
    assert eval_cubeless_checker.returncode == 0, eval_cubeless_checker.stderr
    assert json.loads(eval_cubeless_checker.stdout)["moves"][0]["move"] == "8/5 6/5"

    # Invalid arguments and runtime errors emit structured JSON with rc=2 when --json is set.
    for bad_args in (
        ("probe", "--level", "rollout", "--json"),
        ("probe", "--threads", "-1", "--json"),
        ("eval", "--threads", "-5", "--json"),
        ("eval", "--top", "-2", "--json"),
        ("eval", "--level", "invalid", "--json"),
        ("eval", "--dice", "7", "1", "--json"),
        ("eval", "--gnubg-id", "AAAAAAAAAAAAAAAAAAAA", "--json"),
        ("eval", "--cubeless", "--json"),
    ):
        err_proc = run_cli(*bad_args)
        assert err_proc.returncode == 2, (bad_args, err_proc.stdout, err_proc.stderr)
        err_json = json.loads(err_proc.stdout)
        assert err_json["ok"] is False
        assert isinstance(err_json["error"], str) and err_json["error"]


def test_available_models_filters_missing_weights(tmp_path, monkeypatch):
    from neongammon import weights

    avail = weights.available_models()
    assert avail == sorted(weights.MODELS)
    assert set(avail) <= set(weights.MODELS)

    # With an empty models dir, no models are reported available.
    monkeypatch.setattr(weights, "_models_dir", lambda: str(tmp_path))
    assert weights.available_models() == []


def test_sdist_contents_verifier_enforces_allowlist_and_bounds(tmp_path):
    import io
    import tarfile

    from tests import sdist_contents

    root = Path(__file__).resolve().parent.parent
    pyproject_path = root / "pyproject.toml"
    pyproject = sdist_contents.tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    expected_includes = list(pyproject["tool"]["scikit-build"]["sdist"]["include"])

    def write_tar(name: str, extra_files: list[str] = (), drop_files: set[str] = frozenset()) -> Path:
        archive = tmp_path / name
        rel_files = (list(sdist_contents.REQUIRED_BUILD_FILES) + expected_includes + list(extra_files))
        with tarfile.open(archive, "w:gz") as tf:
            for rel in rel_files:
                if rel in drop_files:
                    continue
                payload = b"x"
                info = tarfile.TarInfo(name=f"neongammon-0.0.0/{rel}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
        return archive

    ok_tar = write_tar("ok.tar.gz")
    summary = sdist_contents.verify_sdist(ok_tar, pyproject_path)
    assert summary["included_assets"] == len(expected_includes)

    missing_tar = write_tar("missing.tar.gz", drop_files={"CMakeLists.txt"})
    with pytest.raises(AssertionError, match="missing required build files"):
        sdist_contents.verify_sdist(missing_tar, pyproject_path)

    leaked_model = write_tar("leaked_model.tar.gz", extra_files=["models/extra.weights"])
    with pytest.raises(AssertionError, match="leaked unexpected models/ or data/"):
        sdist_contents.verify_sdist(leaked_model, pyproject_path)

    leaked_tests = write_tar("leaked_tests.tar.gz", extra_files=["tests/test_x.py"])
    with pytest.raises(AssertionError, match="leaked excluded directories"):
        sdist_contents.verify_sdist(leaked_tests, pyproject_path)

    for leaked_dir in ("docs/index.md", "docs-theme/x.css", ".github/workflows/ci.yml",
                       "build-asan/test_native_core", ".beads/hooks/pre-commit", ".agents/skills/SKILL.md"):
        leaked_tar = write_tar(f"leaked_{Path(leaked_dir).parts[0]}.tar.gz", extra_files=[leaked_dir])
        with pytest.raises(AssertionError, match="leaked excluded directories"):
            sdist_contents.verify_sdist(leaked_tar, pyproject_path)

    leaked_file = write_tar("leaked_zensical.tar.gz", extra_files=["zensical.toml"])
    with pytest.raises(AssertionError, match="leaked excluded files"):
        sdist_contents.verify_sdist(leaked_file, pyproject_path)

    leaked_tdinit = write_tar("leaked_tdinit.tar.gz", extra_files=["foo_tdinit.bin"])
    with pytest.raises(AssertionError, match="leaked tdinit"):
        sdist_contents.verify_sdist(leaked_tdinit, pyproject_path)


def test_cli_probe_fails_when_bearoff_db_is_missing(monkeypatch, capsys):
    """Issue #176: probe must fail when the bundled bearoff DB is absent."""
    from neongammon import cli, weights

    monkeypatch.setattr(weights, "bearoff_db_path", lambda: None)

    rc_json = cli.main(["probe", "--level", "1ply", "--json"])
    assert rc_json == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "bearoff" in payload["error"].lower()

    rc_text = cli.main(["probe", "--level", "1ply"])
    assert rc_text == 1
    captured = capsys.readouterr()
    assert "PROBE FAILED:" in captured.err
    assert "bearoff" in captured.err.lower()


@pytest.mark.parametrize(
    "exc",
    [
        PermissionError("permission denied"),
        TypeError("unexpected type"),
    ],
)
def test_cli_main_catches_oserror_and_typeerror_in_json_mode(monkeypatch, capsys, exc):
    """Issue #176: cli.main catches generic OSError and TypeError cleanly in --json mode."""
    from neongammon import cli

    def _boom(_args):
        raise exc

    monkeypatch.setattr(cli, "_cmd_eval", _boom)
    rc = cli.main(["eval", "--level", "1ply", "--json"])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload == {"ok": False, "error": str(exc)}


def test_cli_json_rejects_non_finite_values(monkeypatch, capsys):
    """Issue #176: CLI JSON serialization passes allow_nan=False."""
    from neongammon import cli

    monkeypatch.setattr(cli, "runtime_info", lambda: {"version": "test", "bad": float("nan")})
    rc = cli.main(["info", "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "nan" in payload["error"].lower() or "json" in payload["error"].lower()


def test_runtime_info_when_native_is_unavailable(monkeypatch):
    """runtime_info degrades cleanly when bgbot_cpp cannot be loaded."""
    from neongammon import runtime as rt

    info = rt.runtime_info()
    assert info["abi_version"] == 5
    assert info["expected_abi_version"] == 5

    def _fail():
        raise ImportError("no native")

    monkeypatch.setattr(rt, "load_native", _fail)
    no_native = rt.runtime_info()
    assert no_native["native_available"] is False
    assert no_native["abi_version"] is None
    assert no_native["native_error"] == "no native"


@pytest.mark.parametrize(
    "bad_id",
    [
        "zzzzzzzzzzzzzzzzzzzz",  # 20-char nn key outside A..P
        "AQAAAAAAAAAA/w",        # 14-char base64 with trailing 1-bits after i >= 2
        "4HPwATDgc/ABMP",        # 14-char base64 with non-zero padding bits
    ],
)
def test_gnubg_position_id_strict_validation(bad_id, capsys):
    """Issue #150: reject non-A..P chars, trailing 1-bits, and non-canonical base64 padding."""
    from neongammon import cli
    from neongammon.data import board_from_gnubg_position_string

    assert cli._decode_gnubg_position_id("4HPwATDgc/ABMA") == STARTING_BOARD

    if len(bad_id) == 20:
        with pytest.raises(ValueError):
            board_from_gnubg_position_string(bad_id)

    with pytest.raises(ValueError):
        cli._decode_gnubg_position_id(bad_id)

    rc = cli.main(["eval", "--gnubg-id", bad_id, "--level", "1ply", "--json"])
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert isinstance(out["error"], str) and out["error"]
