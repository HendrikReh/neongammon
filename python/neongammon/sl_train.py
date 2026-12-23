# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""GPU supervised-learning (SL) training of one network on Apple MLX.

The training scripts call :func:`supervised_train` and
:func:`supervised_train_preencoded`, which run on the Apple GPU through MLX
(``pip install mlx``). The update rules:

* N_inputs -> N_hidden (sigmoid) -> 5 (sigmoid); sigmoid-MSE output delta
  ``(t - p) * p * (1 - p)``, scaled by the per-sample weight when given, and
  backpropagated through the output weights as they were before the step.
* Plain SGD: every weight and bias moves by ``alpha / batch_rows`` times its
  summed batch gradient (the final, partial batch uses its own row count).
* One epoch is one pass over the shuffled data; when benchmark scenarios are
  given, the net is scored on the CPU after every epoch and the best-scoring
  weights are written to ``save_path + ".best"``; ``save_path`` is written every
  ``print_interval`` epochs and after the last one.
* Weights start from ``weights_path``, or from ``bgbot_cpp.NeuralNetwork``'s
  random init with the same ``seed``.

The shuffle order comes from NumPy.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from ._native import load_native

NUM_OUTPUTS = 5
_EVAL_EVERY = 16  # MLX steps between forced evaluations (bounds the lazy graph)


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def mlx_available() -> bool:
    """True when MLX can be imported and has a Metal GPU device.

    Probes ``mlx.core`` in a short subprocess before any in-process import so
    a native ``SIGABRT`` during Metal initialization (e.g. in sandboxed or
    headless macOS environments) cleanly returns ``False``.
    """
    loaded = sys.modules.get("mlx.core")
    if loaded is not None:
        try:
            return bool(loaded.metal.is_available())
        except (AttributeError, RuntimeError):
            return False
    try:
        if (
            importlib.util.find_spec("mlx") is None
            or importlib.util.find_spec("mlx.core") is None
        ):
            return False
    except (ImportError, ValueError):
        return False
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import mlx.core as mx; print(int(bool(mx.metal.is_available())))",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["1"]


def backend() -> str | None:
    """``"mlx"``, or ``None`` when MLX is unavailable."""
    return "mlx" if mlx_available() else None


def gpu_available() -> bool:
    """True when the MLX trainer can run."""
    return backend() is not None


# ---------------------------------------------------------------------------
# Weight files (NeuralNetwork::save_weights format)
# ---------------------------------------------------------------------------

_WEIGHT_MAGIC = b"NGWT"
_WEIGHT_SCHEMA = 1
_ENCODERS = {196: 1, 244: 2}


def read_weights(path: str):
    """Read legacy and versioned weights as matrices and bias vectors."""
    with open(path, "rb") as f:
        versioned = f.read(4) == _WEIGHT_MAGIC
        if versioned:
            header = f.read(20)
            if len(header) != 20:
                raise ValueError("Incomplete versioned weight header")
            schema, encoder, nh, ni, no = struct.unpack("<5I", header)
            if schema != _WEIGHT_SCHEMA or encoder != _ENCODERS.get(ni) or no != 5:
                raise ValueError("Unsupported weight schema, encoder, or output width")
        else:
            f.seek(0)
            header = f.read(12)
            if len(header) != 12:
                raise ValueError("Incomplete weight header")
            nh, ni, no = struct.unpack("<3i", header)
        hidden_bytes = nh * (ni + 1) * 4
        output_bytes = no * (nh + 1) * 4
        remaining = os.fstat(f.fileno()).st_size - f.tell()
        required = hidden_bytes + output_bytes
        if min(nh, ni, no) <= 0 or remaining != required:
            raise ValueError("Weight file size does not match its topology")
        hidden = np.frombuffer(f.read(hidden_bytes), dtype="<f4").reshape(nh, ni + 1)
        output = np.frombuffer(f.read(output_bytes), dtype="<f4").reshape(no, nh + 1)
    return _unpack_layers(hidden, output)


def _unpack_layers(hidden, output):
    return (hidden[:, :-1].copy(), hidden[:, -1].copy(),
            output[:, :-1].copy(), output[:, -1].copy())


def _pack_layers(w_h, b_h, w_o, b_o):
    w_h, b_h, w_o, b_o = (np.asarray(a, dtype=np.float32) for a in (w_h, b_h, w_o, b_o))
    return (np.concatenate([w_h, b_h[:, None]], axis=1),
            np.concatenate([w_o, b_o[:, None]], axis=1))


def write_weights(path: str, w_h, b_h, w_o, b_o, *, versioned: bool = False) -> None:
    """Write bias in the last column, with an optional versioned header."""
    hidden, output = _pack_layers(w_h, b_h, w_o, b_o)
    if not (np.all(np.isfinite(hidden)) and np.all(np.isfinite(output))):
        raise ValueError("weights must contain only finite values")
    nh, columns = hidden.shape
    ni = columns - 1
    if versioned:
        encoder = _ENCODERS.get(ni)
        if encoder is None or nh < 1 or output.shape != (5, nh + 1):
            raise ValueError("Unsupported versioned weight topology")
        header = _WEIGHT_MAGIC + struct.pack("<5I", _WEIGHT_SCHEMA, encoder, nh, ni, 5)
    else:
        header = struct.pack("<3i", nh, ni, output.shape[0])
    target = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(target))
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=parent, prefix=".weights_", suffix=".tmp", delete=False
        ) as f:
            tmp_path = f.name
            f.write(header)
            f.write(hidden.astype("<f4").tobytes())
            f.write(output.astype("<f4").tobytes())
        os.replace(tmp_path, target)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _initial_weights(weights_path: str, n_hidden: int, n_inputs: int, seed: int):
    if weights_path:
        w = read_weights(weights_path)
        if w[0].shape != (n_hidden, n_inputs):
            raise RuntimeError(
                f"{weights_path} is {w[0].shape[0]}h x {w[0].shape[1]} inputs, "
                f"expected {n_hidden}h x {n_inputs}")
        if w[2].shape != (NUM_OUTPUTS, n_hidden):
            raise RuntimeError(
                f"{weights_path} has output shape {w[2].shape[0]} x {w[2].shape[1]}, "
                f"expected {NUM_OUTPUTS} x {n_hidden}")
        return w
    # Random init: NeuralNetwork(nh, ni, eps=0.1, seed), as the C++ trainers use.
    bgbot_cpp = load_native()
    nn = bgbot_cpp.NeuralNetwork(n_hidden, n_inputs, 0.1, seed)
    return _unpack_layers(*nn._get_weights())


# ---------------------------------------------------------------------------
# MLX trainer
# ---------------------------------------------------------------------------

def _make_step(mx, with_sample_weights: bool):
    def step(w_h, b_h, w_o, b_o, x, y, sw, lr):
        h = mx.sigmoid(x @ w_h.T + b_h)
        o = mx.sigmoid(h @ w_o.T + b_o)
        d_o = (y - o) * o * (1.0 - o)
        if with_sample_weights:
            d_o = d_o * sw[:, None]
        bp = d_o @ w_o                      # through the pre-update output weights
        d_h = bp * h * (1.0 - h)
        return (w_h + lr * (d_h.T @ x), b_h + lr * d_h.sum(axis=0),
                w_o + lr * (d_o.T @ h), b_o + lr * d_o.sum(axis=0))
    return mx.compile(step)


def _validate_train_args(n_pos: int, alpha, epochs, batch_size) -> tuple[float, int, int]:
    if n_pos <= 0:
        raise ValueError(f"Expected at least one training position, got n_pos={n_pos}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or int(batch_size) <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or int(epochs) < 0:
        raise ValueError(f"epochs must be a non-negative integer, got {epochs!r}")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.number))
        or not math.isfinite(float(alpha))
        or float(alpha) < 0.0
    ):
        raise ValueError(f"alpha must be a finite non-negative number, got {alpha!r}")
    return float(alpha), int(epochs), int(batch_size)


def _mlx_supervised_train(inputs, targets, weights_path, n_hidden, n_inputs, alpha,
                          epochs, batch_size, seed, print_interval, save_path,
                          benchmark_scenarios, sample_weights, label):
    t_start = time.perf_counter()
    inputs = np.ascontiguousarray(inputs, dtype=np.float32)
    targets = np.ascontiguousarray(targets, dtype=np.float32)
    if inputs.ndim != 2 or inputs.shape[1] != n_inputs:
        raise RuntimeError(f"inputs must be [N, {n_inputs}], got {inputs.shape}")
    n_pos = inputs.shape[0]
    alpha, epochs, batch_size = _validate_train_args(n_pos, alpha, epochs, batch_size)
    if targets.shape != (n_pos, NUM_OUTPUTS):
        raise RuntimeError(f"targets must be [{n_pos}, 5], got {targets.shape}")
    if not np.all(np.isfinite(inputs)):
        raise ValueError("inputs must contain only finite values")
    if not np.all(np.isfinite(targets)):
        raise ValueError("targets must contain only finite values")
    if sample_weights is not None:
        sample_weights = np.ascontiguousarray(sample_weights, dtype=np.float32)
        if sample_weights.shape != (n_pos,):
            raise RuntimeError(f"sample_weights must be [{n_pos}], got {sample_weights.shape}")
        if not np.all(np.isfinite(sample_weights)):
            raise ValueError("sample_weights must contain only finite values")
        if not np.all(sample_weights >= 0):
            raise ValueError("sample_weights must be non-negative")
    import mlx.core as mx  # pyright: ignore[reportMissingImports]
    print_interval = max(1, int(print_interval))

    x_all = mx.array(inputs)
    y_all = mx.array(targets)
    sw_all = mx.array(sample_weights) if sample_weights is not None else None
    params = [mx.array(a) for a in _initial_weights(weights_path, n_hidden, n_inputs, seed)]
    step: Any = _make_step(mx, sw_all is not None)
    dummy_sw = mx.zeros((1,), dtype=mx.float32)

    scenarios = benchmark_scenarios if benchmark_scenarios is not None and len(benchmark_scenarios) else None
    best_path = f"{save_path}.best" if save_path else ""
    result = {"best_score": 1e9, "best_epoch": -1, "epochs_completed": 0,
              "total_seconds": 0.0, "weights_path": save_path,
              "best_weights_path": best_path}
    scores: list[float] = []
    rng = np.random.default_rng(seed)

    def host_weights():
        mx.eval(params)
        return [np.array(p) for p in params]

    # Learning rate per batch: alpha / rows, with rows < batch_size only for the
    # final partial batch of each epoch.
    lr_full = mx.array(alpha / batch_size, dtype=mx.float32)
    tail_rows = n_pos % batch_size
    lr_tail = mx.array(alpha / tail_rows, dtype=mx.float32) if tail_rows else lr_full
    n_steps = 0

    for epoch in range(epochs):
        order = mx.array(rng.permutation(n_pos).astype(np.int32))
        for start in range(0, n_pos, batch_size):
            idx = order[start:start + batch_size]
            x = mx.take(x_all, idx, axis=0)
            y = mx.take(y_all, idx, axis=0)
            sw = mx.take(sw_all, idx, axis=0) if sw_all is not None else dummy_sw
            lr = lr_full if start + batch_size <= n_pos else lr_tail
            params = list(step(*params, x, y, sw, lr))
            n_steps += 1
            if n_steps % _EVAL_EVERY == 0:
                mx.eval(params)

        report = epoch % print_interval == 0 or epoch == epochs - 1
        checkpoint = save_path and report
        weights = host_weights() if scenarios is not None or checkpoint else None
        score = -1.0
        if scenarios is not None:
            bgbot_cpp = load_native()
            score = bgbot_cpp._score_benchmarks_nn_arrays(scenarios, *_pack_layers(*weights)).score()
            scores.append(score)

        if report:
            line = (f"Epoch {epoch:4d}  score={score:.2f}  "
                    f"time={time.perf_counter() - t_start:.1f}s")
            if len(scores) >= 10:
                avg = sum(scores[-10:]) / 10
                line += f"  avg10={avg:.2f}"
                if len(scores) >= 20:
                    line += f" ({avg - sum(scores[-20:-10]) / 10:+.2f})"
            print(line, flush=True)

        if score >= 0 and score < result["best_score"]:
            result["best_score"] = score
            result["best_epoch"] = epoch
            if best_path:
                write_weights(best_path, *weights)
        if checkpoint:
            write_weights(save_path, *weights)
        result["epochs_completed"] = epoch + 1

    result["total_seconds"] = time.perf_counter() - t_start
    return result


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def supervised_train_preencoded(inputs, targets, weights_path="", n_hidden=120,
                                n_inputs=196, alpha=1.0, epochs=100, batch_size=4096,
                                seed=42, print_interval=1, save_path="",
                                benchmark_scenarios=None, sample_weights=None, label=""):
    """SL training on pre-encoded inputs ``[N, n_inputs]`` and targets ``[N, 5]``.

    Returns a dict with ``best_score``, ``best_epoch``, ``epochs_completed``,
    ``total_seconds``, ``weights_path`` and ``best_weights_path``.
    """
    inputs_arr = np.asarray(inputs)
    if inputs_arr.ndim != 2 or inputs_arr.shape[1] != n_inputs:
        raise RuntimeError(f"inputs must be [N, {n_inputs}], got {inputs_arr.shape}")
    alpha, epochs, batch_size = _validate_train_args(
        inputs_arr.shape[0], alpha, epochs, batch_size
    )
    if not mlx_available():
        raise RuntimeError("No GPU SL trainer: MLX is not installed (pip install mlx)")
    return _mlx_supervised_train(
        inputs_arr, targets, weights_path, n_hidden, n_inputs, alpha, epochs,
        batch_size, seed, print_interval, save_path, benchmark_scenarios,
        sample_weights, label)


def supervised_train(boards, targets, weights_path="", n_hidden=120, n_inputs=196,
                     alpha=1.0, epochs=100, batch_size=4096, seed=42, print_interval=1,
                     save_path="", benchmark_scenarios=None, sample_weights=None, label=""):
    """SL training on boards ``[N, 26]`` (encoded on the CPU first) and targets ``[N, 5]``.

    Same arguments and return dict as :func:`supervised_train_preencoded`.
    """
    boards = np.ascontiguousarray(boards, dtype=np.int32)
    if boards.ndim != 2 or boards.shape[1] != 26:
        raise RuntimeError("boards must be shape [N, 26]")
    alpha, epochs, batch_size = _validate_train_args(
        boards.shape[0], alpha, epochs, batch_size
    )
    if not mlx_available():
        raise RuntimeError("No GPU SL trainer: MLX is not installed (pip install mlx)")
    kind = backend()
    bgbot_cpp = load_native()
    inputs = bgbot_cpp.encode_boards_batch(boards, n_inputs)
    msg = (f"Pre-encoded {len(boards)} positions ({n_inputs} inputs each)  hidden={n_hidden}"
           f"  alpha={alpha}  batch={batch_size}  seed={seed}")
    if label:
        msg += f"  [{label}]"
    if sample_weights is not None:
        msg += "  (sample weights enabled)"
    print(msg + f"  [backend: {kind or 'none'}]", flush=True)
    return supervised_train_preencoded(
        inputs, targets, weights_path=weights_path, n_hidden=n_hidden,
        n_inputs=n_inputs, alpha=alpha, epochs=epochs, batch_size=batch_size,
        seed=seed, print_interval=print_interval, save_path=save_path,
        benchmark_scenarios=benchmark_scenarios, sample_weights=sample_weights,
        label=label)
