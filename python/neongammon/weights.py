# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Weight configuration for the NeonGammon routed neural-network evaluator.

The PRODUCTION_MODEL constant defines which model all scripts and the analyzer
use by default.  Change it here — and only here — to promote a new model.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODELS: dict[str, dict[str, Any]] = {
    "stage11r": {
        # S11R2 (THE production model) -- 24-NN backgame-aware phased routed
        # strategy:
        #   0     purerace       Stage 5's 200h pure-race net
        #   1-16  contact pairs  Stage 9's 16 ordered contact pair slots
        #                        (13 distinct files via canonical_map)
        #   17    bg_deep        21/31/32 (both anchors on the 1/2/3 points)
        #   18    bg_middle      41/42/51/52 (one anchor on 1/2, one higher)
        #   19    bg_double      43/53/54 (two anchors, none deeper than 3-pt)
        #   20    bg_p3          early-containment positions
        #   21    bg_containment escaper-centric containment rule
        #   22    bg_snake       far-side prime trapping a straggler (root-pinned)
        #   23    bg_massive     massive backgame family (per-node routed)
        # Routing: snake -> containment -> massive -> trio (by category) ->
        # P3 -> standard pair NN; see select_nn_idx() in neural_net_routing.cpp.
        "hidden": (200,) + (400,) * 23,
        "pattern": "sl_s9_{plan}.weights.best",
        "overrides": {"purerace": "sl_s5_purerace.weights.best"},
        "plans": "backgame_pair_phased",
        "routing": {
            "backgame_categories": (17, 18, 19),
            "early_containment": 20,
            "containment": 21,
            "snake": 22,
            "massive": 23,
            "root_pins": (22,),
        },
        "canonical_map": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 12, 13, 14, 12, 12],
        "extra_backgame": [
            "sl_s11r_bg_deep.weights.best",
            "sl_s11r_bg_middle.weights.best",
            "sl_s11r_bg_double.weights.best",
            "sl_s11r_bg_p3.weights.best",
            "sl_s11r_bg_containment.weights.best",
            "sl_s11r_bg_snake.weights.best",
            "sl_s11r_bg_massive.weights.best",
        ],
    },
    "stage13": {
        # Stage 13 (DCFN v6.3) -- unified direct cubeful neural engine
        # predicting 78 mutually exclusive settled-cube (1..32+) outcomes and
        # cubeless probabilities from a single packed .dcfn binary, without
        # requiring a bearoff DB for evaluation.
        "hidden": (160,),
        "plans": "direct_cubeful",
        "plan_names": ("unified_dcfn",),
        "files": ["sl_s13_cubeful.dcfn"],
    },
}

# *** THE production model — change this single line to promote a new model ***
PRODUCTION_MODEL: str = "stage13"

# 17 base pair plan names (1 purerace + 16 ordered contact pairs)
_PAIR_PLANS = (
    "purerace",
    "race_race", "race_att", "race_prim", "race_anch",
    "att_race", "att_att", "att_prim", "att_anch",
    "prim_race", "prim_att", "prim_prim", "prim_anch",
    "anch_race", "anch_att", "anch_prim", "anch_anch",
)

# 7 Stage 11 specialist slots
_SPECIALIST_PLANS = (
    "bg_deep", "bg_middle", "bg_double",
    "bg_p3", "bg_containment", "bg_snake", "bg_massive",
)

_PLAN_NAMES = _PAIR_PLANS + _SPECIALIST_PLANS

# Bearoff database filename (stored in data/ directory)
BEAROFF_DB_FILENAME = "bearoff_1sided.db"

# Pinned SHA-256 digests for all bundled model weights (21 files) and the
# one-sided bearoff database.  Keyed by filename so verification works across
# source-tree checkouts (models/, data/) and installed wheels (_assets/).
BUNDLED_ASSET_SHA256: dict[str, str] = {
    "bearoff_1sided.db": "907bbe0042dadfa14840a9f470b6b5adac213d5b2c17dc0e41aec27b087e3fe6",
    "sl_s11r_bg_containment.weights.best": "4b7acf206e74986c1995424360f2bb937833c5bb5dec62e11f20223c2702a0e5",
    "sl_s11r_bg_deep.weights.best": "6d0d7d62bbaf64fffdc4beb30cc2491285b3f290725426b0fc9e59eb63d0c05e",
    "sl_s11r_bg_double.weights.best": "b854f23bd39f95d0ca1b93240b018d56ee092f2d971ba8678cc8ce9690f3a50b",
    "sl_s11r_bg_massive.weights.best": "1dc49300b8f1ed421b40e2645791fddf6aaff9a957f9dfe49fe61f1fc581c60d",
    "sl_s11r_bg_middle.weights.best": "821397c84bb96c9532304bbddb92948b62a3056d36090d5a11ab8f9023e9d551",
    "sl_s11r_bg_p3.weights.best": "09f9b98096af8f1fa8ae7b69bd54b33856cf651198662cdf73824970c61497d4",
    "sl_s11r_bg_snake.weights.best": "2a2c0c60c3c5230bba5e3d5a21b1c43795b0e6183e261924dcefe3f0b798dd95",
    "sl_s13_cubeful.dcfn": "37fe7c598f82e99f035afa568db827cbb234ed0fe96e78c15d7cc2db16b42c87",
    "sl_s5_purerace.weights.best": "4f3bedb89abe0fc0fa9550eea2a3dafb263ef124c0cb10f7dd6bdef415505d3d",
    "sl_s9_anch_att.weights.best": "94345949736aed37fad339d56f7c3c5a386da3303e4c975bc20fe31de4b3c3b1",
    "sl_s9_anch_race.weights.best": "522e1de2d65d7d8c0b2f571b9cfab8b5f3113c68d194b0ad3414025a86d065bf",
    "sl_s9_att_anch.weights.best": "58bdecf6930f4c1897a47c85a4f9863e533641b0029a5593bc0b6ac498dfd801",
    "sl_s9_att_att.weights.best": "239447eb28eb48ce0800c395a0f066568cf863eb15241552264a751f2150b243",
    "sl_s9_att_prim.weights.best": "fb112487b9ff4f4cc810f8f88f3ffab357c9f7ce8a900dd0aa45374189c2ae05",
    "sl_s9_att_race.weights.best": "cd40466951c3a78b4f7b22d98664aab66258857c6e7ff6f15d51f2222543ecb9",
    "sl_s9_prim_anch.weights.best": "453fa330381d33480b6720e14ed189f08a156394d6e4ad965b283e8fd45b7b04",
    "sl_s9_prim_att.weights.best": "002d3486dc279ca0da611de325400deed58c9162ff147e710b6ddbe4b26d53f6",
    "sl_s9_prim_race.weights.best": "6a466f82c474175a5a3f04e11568426c0b86538a08c99e2990c49af49c6d7ae4",
    "sl_s9_race_anch.weights.best": "137d9da64e17898ba954a677d58bfed62d144d5de99431c5462ea0a55d7e90e0",
    "sl_s9_race_att.weights.best": "aa13ecc8dcfb7c2a46e00bff83947bfbacbc6832b625515dcea6a0582300e1e7",
    "sl_s9_race_prim.weights.best": "ea4252b68134a5eea8fbdc5149a9b2e197a7d9f4025fea0432b7a296dc4e3754",
    "sl_s9_race_race.weights.best": "e1bd7faa62adc6a87012357f3773fae89eec15f387200062e717af07506354f9",
}


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Compute the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(os.fspath(path), "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_file_sha256(
    path: str | os.PathLike[str],
    expected_sha256: str | None = None,
) -> str:
    """Verify a file's SHA-256 digest against *expected_sha256* or :data:`BUNDLED_ASSET_SHA256`.

    Returns the computed hex digest. Raises :class:`FileNotFoundError` if *path*
    does not exist, or :class:`ValueError` if an expected digest is known and
    does not match.
    """
    file_path = os.fspath(path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Asset file not found: {file_path}")
    actual = sha256_file(file_path)
    expected = (
        expected_sha256
        if expected_sha256 is not None
        else BUNDLED_ASSET_SHA256.get(os.path.basename(file_path))
    )
    if expected is not None and actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {file_path}: expected {expected}, got {actual}"
        )
    return actual


def _models_dir() -> str:
    """Return the absolute path to the directory containing weight files.

    Prefers the bundled-asset location (``neongammon/_assets/models/`` inside the
    installed package) when present — this is what ``pip install neongammon``
    produces. Falls back to the source-tree layout (``neongammon/models/``) for
    editable installs and in-repo execution.
    """
    pkg_dir = os.path.dirname(__file__)
    bundled = os.path.join(pkg_dir, "_assets", "models")
    if os.path.isdir(bundled):
        return bundled
    return os.path.normpath(
        os.path.join(pkg_dir, os.pardir, os.pardir, "models")
    )


def _data_dir() -> str:
    """Return the absolute path to the directory containing data files.

    Same discovery order as :func:`_models_dir`: bundled assets first, then the
    source-tree ``neongammon/data/`` directory.
    """
    pkg_dir = os.path.dirname(__file__)
    bundled = os.path.join(pkg_dir, "_assets", "data")
    if os.path.isdir(bundled):
        return bundled
    return os.path.normpath(
        os.path.join(pkg_dir, os.pardir, os.pardir, "data")
    )


def bearoff_db_path() -> str | None:
    """Return the path to the bearoff database file, or None if not found."""
    path = os.path.join(_data_dir(), BEAROFF_DB_FILENAME)
    return path if os.path.exists(path) else None


def default_weights() -> WeightConfig:
    """Return the production model's :class:`WeightConfig`."""
    return WeightConfig.from_model(PRODUCTION_MODEL)


def available_models() -> list[str]:
    """Return registered model names whose weight files all exist on disk."""
    available: list[str] = []
    for name in MODELS:
        cfg = WeightConfig.from_model(name)
        if all(os.path.exists(path) for path in cfg.weight_paths_list):
            available.append(name)
    return available


def is_direct_cubeful_model(model_or_weights: str | WeightConfig | None = None) -> bool:
    """Return True if *model_or_weights* refers to a ``direct_cubeful`` model (e.g. ``stage13``)."""
    if model_or_weights is None:
        model_or_weights = PRODUCTION_MODEL
    if isinstance(model_or_weights, str):
        cfg = MODELS.get(model_or_weights)
        return bool(cfg is not None and cfg.get("plans") == "direct_cubeful")
    return getattr(model_or_weights, "strategy_type", None) == "direct_cubeful"


@dataclass
class WeightConfig:
    """Weight paths, hidden sizes, and routing manifest for a routed model.

    Stores weight paths and hidden sizes as parallel lists (index 0 = purerace,
    indices 1-16 = ordered contact pairs, indices 17-23 = Stage 11 specialists).
    """

    paths: list[str]
    hiddens: list[int]
    strategy_type: str = "backgame_pair_phased"
    routing: dict[str, int | tuple[int, ...]] | None = None
    _plan_names: tuple[str, ...] | None = None

    @property
    def weight_args(self) -> tuple[list[str], list[int]]:
        """(weight_paths, hidden_sizes) for passing to C++ routed bindings."""
        return (self.paths, self.hiddens)

    @property
    def hidden_sizes(self) -> tuple[int, ...]:
        """Hidden sizes as a tuple."""
        return tuple(self.hiddens)

    @property
    def weight_paths_list(self) -> list[str]:
        """Weight paths as a list."""
        return self.paths

    @property
    def hidden_sizes_list(self) -> list[int]:
        """Hidden sizes as a list."""
        return self.hiddens

    @property
    def plan_names(self) -> tuple[str, ...]:
        """Tuple of plan names matching this config's length."""
        if self._plan_names is not None:
            return self._plan_names
        n = len(self.paths)
        if n <= len(_PLAN_NAMES):
            return _PLAN_NAMES[:n]
        return _PLAN_NAMES + tuple(f"nn_{i}" for i in range(len(_PLAN_NAMES), n))

    @property
    def weight_paths(self) -> dict[str, str]:
        """Dict mapping plan name to weight file path."""
        return {name: path for name, path in zip(self.plan_names, self.paths)}

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def default(cls) -> WeightConfig:
        """Return the production model's WeightConfig.

        Uses the PRODUCTION_MODEL constant defined at the top of this module.
        """
        return cls.from_model(PRODUCTION_MODEL)

    @classmethod
    def from_model(cls, name: str) -> WeightConfig:
        """Build a weight config from a registered model name.

        Handles NN sharing via canonical_map: aliased indices use the
        canonical plan's weight file path.

        Raises KeyError if the name is not in MODELS.
        """
        if name not in MODELS:
            available = ", ".join(sorted(MODELS))
            raise KeyError(
                f"Unknown model {name!r}. Available: {available}"
            )
        cfg = MODELS[name]
        hidden = list(cfg["hidden"])
        models_dir = _models_dir()
        if "files" in cfg:
            paths = [os.path.join(models_dir, f) for f in cfg["files"]]
        else:
            pattern = cfg["pattern"]
            canonical_map = cfg.get("canonical_map", list(range(len(_PAIR_PLANS))))
            overrides = cfg.get("overrides", {})
            paths = []
            for i, plan in enumerate(_PAIR_PLANS):
                if plan in overrides:
                    paths.append(os.path.join(models_dir, overrides[plan]))
                else:
                    canonical_plan = _PAIR_PLANS[canonical_map[i]]
                    paths.append(os.path.join(models_dir, pattern.format(plan=canonical_plan)))
            for extra in cfg.get("extra_backgame", []):
                paths.append(os.path.join(models_dir, extra))
        routing = cfg.get("routing")
        explicit_plan_names = cfg.get("plan_names")
        return cls(
            paths=paths,
            hiddens=hidden,
            strategy_type=cfg.get("plans", "backgame_pair_phased"),
            routing=dict(routing) if routing is not None else None,
            _plan_names=tuple(explicit_plan_names) if explicit_plan_names is not None else None,
        )

    # ------------------------------------------------------------------
    # argparse helpers for scripts
    # ------------------------------------------------------------------

    @staticmethod
    def add_model_arg(parser: argparse.ArgumentParser) -> None:
        """Add a ``--model`` argument that defaults to the production model."""
        parser.add_argument(
            "--model",
            type=str,
            default=PRODUCTION_MODEL,
            help=(
                f"Model name from the registry (default: {PRODUCTION_MODEL}). "
                f"Available: {', '.join(sorted(MODELS))}"
            ),
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> WeightConfig:
        """Build a WeightConfig from parsed argparse args (expects ``args.model``)."""
        return cls.from_model(args.model)

    def validate(self, *, verify_hashes: bool = False) -> None:
        """Check that all weight files exist, and optionally verify SHA-256 digests.

        Raises :class:`FileNotFoundError` if any file is missing, or
        :class:`ValueError` if ``verify_hashes=True`` and a bundled file's
        SHA-256 digest does not match :data:`BUNDLED_ASSET_SHA256`.
        """
        seen: set[str] = set()
        for name, path in zip(self.plan_names, self.paths):
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} weights not found: {path}")
            if verify_hashes and path not in seen:
                seen.add(path)
                verify_file_sha256(path)

    def print_summary(self, label: str | None = None) -> None:
        """Print a short summary of the model configuration."""
        if label:
            print(f"=== {label} ===")
        for name, path, h in zip(self.plan_names, self.paths, self.hiddens):
            print(f"  {name:14s}: {path} ({h}h)")
        print()
