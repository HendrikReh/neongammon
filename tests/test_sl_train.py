# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Tests for neongammon.sl_train (the Apple MLX supervised-learning trainer).

These tests run the MLX trainer for an epoch or two on small random data and compare the resulting weights with a
float64 NumPy implementation of the same update rules, using the same shuffle.
"""

import tempfile

import bgbot_cpp
import numpy as np
import pytest

from neongammon import sl_train
from neongammon.weights import WeightConfigPair

WEIGHTS = WeightConfigPair.from_model('stage9').weight_paths['race_race']


@pytest.fixture
def require_mlx():
    if not sl_train.mlx_available():
        pytest.skip("MLX not available")


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def reference_train(params, x, y, sw, alpha, epochs, batch_size, seed):
    """float64 transcription of the trainer's epoch loop."""
    w_h, b_h, w_o, b_o = (np.asarray(p, dtype=np.float64).copy() for p in params)
    rng = np.random.default_rng(seed)
    n = len(x)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb, yb = x[idx].astype(np.float64), y[idx].astype(np.float64)
            h = _sigmoid(xb @ w_h.T + b_h)
            o = _sigmoid(h @ w_o.T + b_o)
            d_o = (yb - o) * o * (1 - o)
            if sw is not None:
                d_o *= sw[idx][:, None]
            bp = d_o @ w_o
            d_h = bp * h * (1 - h)
            lr = alpha / len(idx)
            w_o += lr * d_o.T @ h
            b_o += lr * d_o.sum(0)
            w_h += lr * d_h.T @ xb
            b_h += lr * d_h.sum(0)
    return w_h, b_h, w_o, b_o


def _data(n, ni, seed=3):
    rng = np.random.default_rng(seed)
    x = (rng.random((n, ni)) < 0.23).astype(np.float32)
    y = rng.random((n, 5)).astype(np.float32)
    sw = rng.uniform(0.5, 4.0, n).astype(np.float32)
    return x, y, sw


def test_weights_file_roundtrip(tmp_path):
    out = tmp_path / 'copy.weights'
    sl_train.write_weights(str(out), *sl_train.read_weights(WEIGHTS))
    assert out.read_bytes() == open(WEIGHTS, 'rb').read()


def test_random_init_matches_neural_network(tmp_path, monkeypatch):
    ref = tmp_path / 'ref.weights'
    bgbot_cpp.NeuralNetwork(40, 196, 0.1, 7).save_weights(str(ref))
    def reject_temporary_file(*args, **kwargs):
        pytest.fail("random initialization wrote an intermediate weight file")

    monkeypatch.setattr(tempfile, "mkstemp", reject_temporary_file)
    for a, b in zip(sl_train._initial_weights('', 40, 196, 7), sl_train.read_weights(str(ref))):
        np.testing.assert_array_equal(a, b)


@pytest.mark.mlx
@pytest.mark.parametrize('use_sw', [False, True])
def test_mlx_matches_reference_update(tmp_path, use_sw, require_mlx):
    # 300 rows at batch 128: two full batches and a partial one per epoch.
    x, y, sw = _data(300, 244)
    sw = sw if use_sw else None
    start = sl_train.read_weights(WEIGHTS)
    save = str(tmp_path / 'net.weights')
    r = sl_train._mlx_supervised_train(
        x, y, WEIGHTS, 400, 244, alpha=3.0, epochs=2, batch_size=128, seed=11,
        print_interval=10, save_path=save, benchmark_scenarios=None,
        sample_weights=sw, label='t')
    assert r['epochs_completed'] == 2 and r['best_epoch'] == -1
    got = sl_train.read_weights(save)
    want = reference_train(start, x, y, sw, 3.0, 2, 128, 11)
    for g, w, s in zip(got, want, start):
        assert np.abs(g - s).max() > 1e-4          # the step really moved the weights
        np.testing.assert_allclose(g, w, rtol=0, atol=2e-5)


@pytest.mark.mlx
def test_random_init_training_runs(tmp_path, require_mlx):
    x, y, _ = _data(200, 196)
    save = str(tmp_path / 'pr.weights')
    r = sl_train._mlx_supervised_train(
        x, y, '', 40, 196, 1.0, 1, 64, 5, 1, save, None, None, '')
    assert r['epochs_completed'] == 1
    want = reference_train(sl_train._initial_weights('', 40, 196, 5), x, y, None, 1.0, 1, 64, 5)
    for g, w in zip(sl_train.read_weights(save), want):
        np.testing.assert_allclose(g, w, rtol=0, atol=2e-5)


@pytest.mark.mlx
def test_backend_reports_a_trainer():
    assert sl_train.backend() in ('mlx', None)
    assert sl_train.gpu_available() == (sl_train.backend() is not None)


@pytest.mark.mlx
@pytest.mark.parametrize("use_scenario_set", [False, True])
def test_mlx_benchmarks_in_memory_and_keeps_file_scoring_parity(monkeypatch, use_scenario_set, require_mlx):
    from neongammon.board import STARTING_BOARD, possible_moves

    board = STARTING_BOARD
    endpoints = possible_moves(board, 3, 1)
    errors = [0.01 * idx for idx in range(len(endpoints))]
    if use_scenario_set:
        scenarios = bgbot_cpp.ScenarioSet()
        scenarios.add(board, 3, 1, endpoints, errors)
    else:
        scenarios = [bgbot_cpp.make_scenario(board, 3, 1, endpoints, errors)]

    def reject_weight_file(*args, **kwargs):
        pytest.fail("benchmarking wrote an intermediate weight file")

    monkeypatch.setattr(sl_train, "write_weights", reject_weight_file)
    x, y, _ = _data(40, 244)
    result = sl_train.supervised_train_preencoded(
        x, y, WEIGHTS, 400, 244, alpha=0.0, epochs=2, batch_size=20,
        benchmark_scenarios=scenarios,
    )
    expected = bgbot_cpp.score_benchmarks_nn(scenarios, WEIGHTS, 400, 244).score()
    assert result["best_score"] == expected
    assert result["best_epoch"] == 0
    assert result["epochs_completed"] == 2


def test_mlx_available_handles_missing_spec_sigabrt_and_caching(monkeypatch):
    import importlib.util
    import subprocess
    import sys

    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    sl_train.mlx_available.cache_clear()
    try:
        # 1. Missing package: returns False without spawning a subprocess.
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        monkeypatch.setattr(
            subprocess, "run",
            lambda *a, **kw: pytest.fail("subprocess.run should not be called when mlx is absent"),
        )
        assert sl_train.mlx_available() is False

        # 2. Subprocess SIGABRT (returncode -6): returns False cleanly.
        sl_train.mlx_available.cache_clear()
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        monkeypatch.setattr(
            subprocess, "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], -6, "", "SIGABRT"),
        )
        assert sl_train.mlx_available() is False

        # 3. Subprocess reports Metal available ("1\n"): returns True and caches result.
        sl_train.mlx_available.cache_clear()
        calls = 0

        def fake_ok(*a, **kw):
            nonlocal calls
            calls += 1
            return subprocess.CompletedProcess(a[0], 0, "1\n", "")

        monkeypatch.setattr(subprocess, "run", fake_ok)
        assert sl_train.mlx_available() is True
        assert sl_train.mlx_available() is True
        assert calls == 1
    finally:
        sl_train.mlx_available.cache_clear()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": -4},
        {"batch_size": True},
        {"epochs": -1},
        {"epochs": False},
        {"alpha": -0.1},
        {"alpha": float("nan")},
        {"alpha": float("inf")},
        {"alpha": True},
    ],
)
def test_supervised_train_rejects_invalid_hyperparameters_before_encoding(monkeypatch, kwargs):
    boards = np.zeros((4, 26), dtype=np.int32)
    inputs = np.zeros((4, 196), dtype=np.float32)
    targets = np.zeros((4, 5), dtype=np.float32)
    monkeypatch.setattr(
        sl_train,
        "load_native",
        lambda: pytest.fail("encode_boards_batch / load_native must not run on invalid args"),
    )
    with pytest.raises(ValueError):
        sl_train.supervised_train(boards, targets, **kwargs)
    with pytest.raises(ValueError):
        sl_train.supervised_train_preencoded(inputs, targets, **kwargs)


def test_supervised_train_rejects_empty_dataset_and_missing_mlx_before_encoding(monkeypatch):
    empty_boards = np.zeros((0, 26), dtype=np.int32)
    empty_inputs = np.zeros((0, 196), dtype=np.float32)
    empty_targets = np.zeros((0, 5), dtype=np.float32)
    monkeypatch.setattr(
        sl_train,
        "load_native",
        lambda: pytest.fail("load_native must not run before validation / mlx_available"),
    )
    with pytest.raises(ValueError, match="n_pos"):
        sl_train.supervised_train(empty_boards, empty_targets)
    with pytest.raises(ValueError, match="n_pos"):
        sl_train.supervised_train_preencoded(empty_inputs, empty_targets)

    boards = np.zeros((4, 26), dtype=np.int32)
    targets = np.zeros((4, 5), dtype=np.float32)
    monkeypatch.setattr(sl_train, "mlx_available", lambda: False)
    with pytest.raises(RuntimeError, match="MLX is not installed"):
        sl_train.supervised_train(boards, targets)


def test_mlx_supervised_train_rejects_non_finite_and_negative_sample_weights():
    base_x = np.zeros((4, 196), dtype=np.float32)
    base_y = np.zeros((4, 5), dtype=np.float32)
    base_sw = np.ones((4,), dtype=np.float32)

    bad_x_nan = base_x.copy()
    bad_x_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="inputs"):
        sl_train._mlx_supervised_train(
            bad_x_nan, base_y, "", 8, 196, 0.1, 1, 4, 1, 1, "", None, None, ""
        )

    bad_x_inf = base_x.copy()
    bad_x_inf[1, 2] = np.inf
    with pytest.raises(ValueError, match="inputs"):
        sl_train._mlx_supervised_train(
            bad_x_inf, base_y, "", 8, 196, 0.1, 1, 4, 1, 1, "", None, None, ""
        )

    bad_y = base_y.copy()
    bad_y[2, 1] = -np.inf
    with pytest.raises(ValueError, match="targets"):
        sl_train._mlx_supervised_train(
            base_x, bad_y, "", 8, 196, 0.1, 1, 4, 1, 1, "", None, None, ""
        )

    bad_sw_nan = base_sw.copy()
    bad_sw_nan[0] = np.nan
    with pytest.raises(ValueError, match="sample_weights"):
        sl_train._mlx_supervised_train(
            base_x, base_y, "", 8, 196, 0.1, 1, 4, 1, 1, "", None, bad_sw_nan, ""
        )

    bad_sw_neg = base_sw.copy()
    bad_sw_neg[3] = -0.25
    with pytest.raises(ValueError, match="non-negative"):
        sl_train._mlx_supervised_train(
            base_x, base_y, "", 8, 196, 0.1, 1, 4, 1, 1, "", None, bad_sw_neg, ""
        )


def test_initial_weights_validates_output_shape(tmp_path):
    bad_path = tmp_path / "bad_out.weights"
    w_h = np.zeros((8, 196), dtype=np.float32)
    b_h = np.zeros((8,), dtype=np.float32)
    w_o = np.zeros((3, 8), dtype=np.float32)
    b_o = np.zeros((3,), dtype=np.float32)
    sl_train.write_weights(str(bad_path), w_h, b_h, w_o, b_o)

    with pytest.raises(RuntimeError, match="output shape"):
        sl_train._initial_weights(str(bad_path), n_hidden=8, n_inputs=196, seed=1)


def test_write_weights_rejects_non_finite_and_cleans_up_temp_on_failure(tmp_path, monkeypatch):
    w_h = np.zeros((4, 196), dtype=np.float32)
    b_h = np.zeros((4,), dtype=np.float32)
    w_o = np.zeros((5, 4), dtype=np.float32)
    b_o = np.zeros((5,), dtype=np.float32)

    for idx in range(4):
        arrays = [w_h.copy(), b_h.copy(), w_o.copy(), b_o.copy()]
        arrays[idx].flat[0] = np.nan if idx % 2 == 0 else np.inf
        target = tmp_path / f"bad_{idx}.weights"
        with pytest.raises(ValueError, match="finite"):
            sl_train.write_weights(str(target), *arrays)
        assert not target.exists()
    assert list(tmp_path.iterdir()) == []

    target = tmp_path / "atomic.weights"
    target.write_bytes(b"original")

    def fail_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(sl_train.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        sl_train.write_weights(str(target), w_h, b_h, w_o, b_o)

    assert target.read_bytes() == b"original"
    assert [p.name for p in tmp_path.iterdir()] == ["atomic.weights"]

