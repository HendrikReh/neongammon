# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Weight configuration for the 5-NN game plan strategy.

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
# Each entry maps a short name to (hidden_sizes, weight_file_pattern).
# weight_file_pattern uses {plan} as placeholder for the plan name
# (purerace, racing, attacking, priming, anchoring).

MODELS: dict[str, dict[str, Any]] = {
    "stage11": {
        # S11R1 -- Stage 11's first round, the back-game-aware phased layout
        # (24 NNs), superseded as the production model by S11R2 ("stage11r"):
        # Stage 9's 17 standard pair NNs carried UNCHANGED (indices 0-16) plus
        #   17 bg_deep    21/31/32  (both anchors on the 1/2/3 points)
        #   18 bg_middle  41/42/51/52 (one anchor on the 1/2 point, one higher)
        #   19 bg_double  43/53/54  (two anchors, none deeper than the 3-pt)
        #   20 bg_p3      early-containment positions the plan-pair gate rejects
        #   21 bg_containment  the escaper-centric containment rule
        #   22 bg_snake   a far-side prime trapping a straggler (root-routed)
        #   23 bg_massive the benchmark's massive family (per-node routed)
        # Routing: snake -> containment -> massive -> trio (by category) ->
        # P3 -> standard pair NN; see select_nn_idx() in neural_net_routing.cpp. The
        # intermediate layouts this grew through (the 20-NN trio, 22-NN
        # "stage11p", 23-NN "stage11s", 24-NN "stage11m") are history in
        # CLAUDE.md; the strategy still accepts 22 or 23 paths for A/B work.
        # Pure race (index 0) is Stage 5's 200h net, not Stage 9's (= S6's
        # 100h): scored against XG 4-ply on the Benchmark PR sample's 608
        # races outside the bearoff DB it is better at 1-ply and 2-ply
        # (PR 0.51 / 0.51 vs 0.60 / 0.73; scripts/export_benchmark_pr_xg.py).
        "hidden": (200,) + (400,) * 23,   # 17 standard + 3 trio + 2 phase + snake + massive = 24
        "pattern": "sl_s9_{plan}.weights.best",   # standard NNs are Stage 9's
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
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
        "extra_backgame": ["sl_s11_bg_deep.weights.best",
                           "sl_s11_bg_middle.weights.best",
                           "sl_s11_bg_double.weights.best",
                           "sl_s11_bg_p3.weights.best",
                           "sl_s11_bg_containment.weights.best",
                           "sl_s11_bg_snake.weights.best",
                           "sl_s11_bg_massive.weights.best"],
    },
    "stage11r": {
        # S11R2 (THE production model) -- upstream's second Stage 11 round:
        # the seven specialists (indices 17-23) retrained on Stage-11-played
        # targets (5,184 paths, 3-ply then 2-ply, never 1-ply), each by its
        # installed net's own recipe. The snake net was retrained again after
        # the snake rule was widened (straggler anywhere behind the prime,
        # 2026-12-02). Same layout, routing and race net as "stage11" in this
        # fork; only the seven specialist files differ.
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
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
        "extra_backgame": ["sl_s11r_bg_deep.weights.best",
                           "sl_s11r_bg_middle.weights.best",
                           "sl_s11r_bg_double.weights.best",
                           "sl_s11r_bg_p3.weights.best",
                           "sl_s11r_bg_containment.weights.best",
                           "sl_s11r_bg_snake.weights.best",
                           "sl_s11r_bg_massive.weights.best"],
    },
    "stage10": {
        # Gated blended backgame hybrid (21 NNs): Stage 9's full 19-NN model
        # carried UNCHANGED (indices 0-18, including sl_s9_player_bg/opponent_bg
        # at 17/18), plus two extra Paskogammon-trained backgame NNs at 19/20.
        # A detected backgame is checked against a precision gate (3+ anchors,
        # or 2 anchors with >=7 back checkers and >=200 pips); OUTSIDE the gate
        # the eval is bit-identical to Stage 9. Inside, both backgame NNs run
        # and their probs are mixed with an anchor-zone weight (0.8/0.7/0.6)
        # scaled by a pip ramp — see the BACKGAME_GATE_*/BACKGAME_BLEND_*
        # constants in neural_net.h. Keeps standard play byte-equal to Stage 9
        # outside rare deep backgames while upgrading exactly the positions the
        # Paskogammon nets are provably better at.
        "hidden": (100,) + (400,) * 20,   # 19 base + 2 extra backgame NNs = 21
        "pattern": "sl_s9_{plan}.weights.best",   # all 19 base NNs are Stage 9's
        "plans": "backgame_pair",
        "routing": {"side_backgame": (17, 18), "blend_extra": (19, 20)},
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12,17,18],
        # v3 = the pasko nets retrained on the S10-gated benchmark/train sets and
        # warm-restarted twice (see CLAUDE.md Stage 10). Gated-benchmark 1-ply ER:
        # 31.62 (v1 shipped nets) -> 28.97 (v3). The gate/blend logic is unchanged.
        "extra_backgame": ["sl_s10_player_bg_v3.weights.best",
                           "sl_s10_opponent_bg_v3.weights.best"],
    },
    "stage9": {
        "hidden": (100,) + (400,) * 18,  # 1 purerace + 18 contact (incl 2 backgame)
        "pattern": "sl_s9_{plan}.weights.best",
        "plans": "backgame_pair",  # uses _BACKGAME_PAIR_PLANS (19 NNs)
        "routing": {"side_backgame": (17, 18)},
        # NN sharing: same as S8 for standard pairs + 2 backgame NNs
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12,17,18],
    },
    "stage8": {
        "hidden": (100,) + (400,) * 16,
        "pattern": "sl_s8_{plan}.weights.best",
        "plans": "pair",  # uses _PAIR_PLANS (17 NNs)
        # NN sharing: same as S7 — indices 11, 15, 16 share index 12.
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
    },
    "stage7": {
        "hidden": (100,) + (300,) * 16,
        "pattern": "sl_s7_{plan}.weights.best",
        "plans": "pair",  # uses _PAIR_PLANS (17 NNs)
        # NN sharing: indices 11 (prim_prim), 15 (anch_prim), 16 (anch_anch)
        # share the NN at index 12 (prim_anch).
        "canonical_map": [0,1,2,3,4,5,6,7,8,9,10,12,12,13,14,12,12],
    },
    "stage6": {
        "hidden": (100, 300, 300, 300, 300),
        "pattern": "sl_s6_{plan}.weights.best",
    },
    "stage5": {
        "hidden": (200, 400, 400, 400, 400),
        "pattern": "sl_s5_{plan}.weights.best",
    },
    "stage5small": {
        "hidden": (100, 200, 200, 200, 200),
        "pattern": "sl_s5s_{plan}.weights.best",
    },
    "stage4": {
        "hidden": (120, 250, 250, 250, 250),
        "pattern": "sl_s4_{plan}.weights.best",
    },
    "stage3": {
        "hidden": (120, 250, 250, 250, 250),
        "pattern": "sl_{plan}.weights.best",
    },
}

# *** THE production model — change this single line to promote a new model ***
PRODUCTION_MODEL: str = "stage11r"

_PLANS = ("purerace", "racing", "attacking", "priming", "anchoring")

# 17-NN pair plan names (1 purerace + 16 ordered contact pairs)
_PAIR_PLANS = (
    "purerace",
    "race_race", "race_att", "race_prim", "race_anch",
    "att_race", "att_att", "att_prim", "att_anch",
    "prim_race", "prim_att", "prim_prim", "prim_anch",
    "anch_race", "anch_att", "anch_prim", "anch_anch",
)

# 19-NN backgame-aware pair plan names (17 standard + 2 backgame)
_BACKGAME_PAIR_PLANS = _PAIR_PLANS + ("player_bg", "opponent_bg")
# Stage 10 pip-routed hybrid: the 19 base NNs plus two extra Paskogammon-trained
# backgame NNs, used only when the backgame side's pip count is high (see the
# C++ BackgameAwarePairStrategy pip routing).
_BACKGAME_PAIR_PLANS_HYBRID = _BACKGAME_PAIR_PLANS + ("player_bg_pasko", "opponent_bg_pasko")
# Stage 11 categorized trio: the 17 standard pair NNs plus one backgame NN per
# category (deep / middle / double-anchor), shared by both sides.
_BACKGAME_PAIR_PLANS_CATEGORIZED = _PAIR_PLANS + ("bg_deep", "bg_middle", "bg_double")
# Stage 11 phased: the trio plus an early-containment NN that takes the
# containment positions Stage 9's plan-pair gate would hand to the standard
# nets. Same length as the Stage 10 hybrid — the strategy type, not the count,
# tells the C++ which layout it is.
_BACKGAME_PAIR_PLANS_PHASED = _BACKGAME_PAIR_PLANS_CATEGORIZED + ("bg_p3", "bg_containment")
# ... and with the snake NN at index 22 (23 NNs; the count tells them apart).
_BACKGAME_PAIR_PLANS_PHASED_SNAKE = _BACKGAME_PAIR_PLANS_PHASED + ("bg_snake",)
_BACKGAME_PAIR_PLANS_PHASED_MASSIVE = _BACKGAME_PAIR_PLANS_PHASED_SNAKE + ("bg_massive",)

# Bearoff database filename (stored in data/ directory)
BEAROFF_DB_FILENAME = "bearoff_1sided.db"

# Pinned SHA-256 digests for all bundled model weights (24 files) and the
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
    "sl_s5_purerace.weights.best": "4f3bedb89abe0fc0fa9550eea2a3dafb263ef124c0cb10f7dd6bdef415505d3d",
    "sl_s9_anch_att.weights.best": "94345949736aed37fad339d56f7c3c5a386da3303e4c975bc20fe31de4b3c3b1",
    "sl_s9_anch_race.weights.best": "522e1de2d65d7d8c0b2f571b9cfab8b5f3113c68d194b0ad3414025a86d065bf",
    "sl_s9_att_anch.weights.best": "58bdecf6930f4c1897a47c85a4f9863e533641b0029a5593bc0b6ac498dfd801",
    "sl_s9_att_att.weights.best": "239447eb28eb48ce0800c395a0f066568cf863eb15241552264a751f2150b243",
    "sl_s9_att_prim.weights.best": "fb112487b9ff4f4cc810f8f88f3ffab357c9f7ce8a900dd0aa45374189c2ae05",
    "sl_s9_att_race.weights.best": "cd40466951c3a78b4f7b22d98664aab66258857c6e7ff6f15d51f2222543ecb9",
    "sl_s9_opponent_bg.weights.best": "26fed902a4d4380059e9bb1676252de276c9dc638ac87e3577d01cf61a2ea2c6",
    "sl_s9_player_bg.weights.best": "c39a3eeefe0a5dbda3309515faa422c47995b2f8bc3443465b7f4e3ea56bc6cd",
    "sl_s9_prim_anch.weights.best": "453fa330381d33480b6720e14ed189f08a156394d6e4ad965b283e8fd45b7b04",
    "sl_s9_prim_att.weights.best": "002d3486dc279ca0da611de325400deed58c9162ff147e710b6ddbe4b26d53f6",
    "sl_s9_prim_race.weights.best": "6a466f82c474175a5a3f04e11568426c0b86538a08c99e2990c49af49c6d7ae4",
    "sl_s9_purerace.weights.best": "9c5e64afa4b2d826b4af54ce3eb5c87e13de75f7a43e27ef812231451ce85545",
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


def is_pair_model(name: str) -> bool:
    """Return True if the named model uses a pair strategy (17-NN or more)."""
    return MODELS.get(name, {}).get("plans") in (
        "pair", "backgame_pair", "backgame_pair_categorized", "backgame_pair_phased")


def is_backgame_pair_model(name: str) -> bool:
    """Return True if the named model uses the backgame-aware pair strategy
    (19, 20 or 21 NNs — the C++ BackgameAwarePairStrategy class)."""
    return MODELS.get(name, {}).get("plans") in (
        "backgame_pair", "backgame_pair_categorized", "backgame_pair_phased")


def default_weights() -> WeightConfig | WeightConfigPair:
    """Return the production model's weight config (correct type auto-detected).

    Returns a :class:`WeightConfig` for 5-NN models and a
    :class:`WeightConfigPair` for pair models (17- or 19-NN).
    """
    if is_pair_model(PRODUCTION_MODEL):
        return WeightConfigPair.from_model(PRODUCTION_MODEL)
    return WeightConfig.from_model(PRODUCTION_MODEL)


def available_models() -> list[str]:
    """Return registered model names whose weight files all exist on disk."""
    available: list[str] = []
    for name in MODELS:
        cfg = WeightConfig.from_model(name)
        if all(os.path.exists(path) for path in cfg.weight_paths_list):
            available.append(name)
    return available


@dataclass
class WeightConfig:
    """Paths to the 5-NN weight files and their hidden-layer sizes."""

    purerace: str
    racing: str
    attacking: str
    priming: str
    anchoring: str
    n_hidden_purerace: int = 200
    n_hidden_racing: int = 400
    n_hidden_attacking: int = 400
    n_hidden_priming: int = 400
    n_hidden_anchoring: int = 400

    #: Strategy type for unified C++ factory functions.
    strategy_type: str = "5nn"

    @property
    def weight_args(self) -> tuple:
        """10-tuple for passing to C++ factory functions."""
        return (
            self.purerace,
            self.racing,
            self.attacking,
            self.priming,
            self.anchoring,
            self.n_hidden_purerace,
            self.n_hidden_racing,
            self.n_hidden_attacking,
            self.n_hidden_priming,
            self.n_hidden_anchoring,
        )

    @property
    def hidden_sizes(self) -> tuple[int, int, int, int, int]:
        """(purerace, racing, attacking, priming, anchoring) hidden sizes."""
        return (
            self.n_hidden_purerace,
            self.n_hidden_racing,
            self.n_hidden_attacking,
            self.n_hidden_priming,
            self.n_hidden_anchoring,
        )

    @property
    def weight_paths(self) -> dict[str, str]:
        """Dict mapping plan name to weight file path."""
        return {
            "purerace": self.purerace,
            "racing": self.racing,
            "attacking": self.attacking,
            "priming": self.priming,
            "anchoring": self.anchoring,
        }

    @property
    def weight_paths_list(self) -> list[str]:
        """Weight paths as a list (for unified C++ factory)."""
        return [self.purerace, self.racing, self.attacking,
                self.priming, self.anchoring]

    @property
    def hidden_sizes_list(self) -> list[int]:
        """Hidden sizes as a list (for unified C++ factory)."""
        return list(self.hidden_sizes)

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def default(cls) -> WeightConfig | WeightConfigPair:
        """Return the production model's WeightConfig.

        Uses the PRODUCTION_MODEL constant defined at the top of this module.
        """
        return cls.from_model(PRODUCTION_MODEL)

    @classmethod
    def from_model(cls, name: str) -> WeightConfig | WeightConfigPair:
        """Build a weight config from a registered model name.

        Auto-dispatches to :class:`WeightConfigPair` for pair/backgame_pair
        models, so callers don't need to know the model type.

        Raises KeyError if the name is not in MODELS.
        """
        if name not in MODELS:
            available = ", ".join(sorted(MODELS))
            raise KeyError(
                f"Unknown model {name!r}. Available: {available}"
            )
        cfg = MODELS[name]
        if is_pair_model(name):
            return WeightConfigPair.from_model(name)
        hidden = cfg["hidden"]
        pattern = cfg["pattern"]
        models_dir = _models_dir()
        paths = {
            plan: os.path.join(models_dir, pattern.format(plan=plan))
            for plan in _PLANS
        }
        return cls(
            purerace=paths["purerace"],
            racing=paths["racing"],
            attacking=paths["attacking"],
            priming=paths["priming"],
            anchoring=paths["anchoring"],
            n_hidden_purerace=hidden[0],
            n_hidden_racing=hidden[1],
            n_hidden_attacking=hidden[2],
            n_hidden_priming=hidden[3],
            n_hidden_anchoring=hidden[4],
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
    def from_args(cls, args: argparse.Namespace) -> WeightConfig | WeightConfigPair:
        """Build a WeightConfig from parsed argparse args (expects ``args.model``)."""
        return cls.from_model(args.model)

    def validate(self, *, verify_hashes: bool = False) -> None:
        """Check that all weight files exist, and optionally verify SHA-256 digests.

        Raises :class:`FileNotFoundError` if any file is missing, or
        :class:`ValueError` if ``verify_hashes=True`` and a bundled file's
        SHA-256 digest does not match :data:`BUNDLED_ASSET_SHA256`.
        """
        seen: set[str] = set()
        for plan, path in self.weight_paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"{plan} weights not found: {path}")
            if verify_hashes and path not in seen:
                seen.add(path)
                verify_file_sha256(path)

    def print_summary(self, label: str | None = None) -> None:
        """Print a short summary of the model configuration."""
        if label:
            print(f"=== {label} ===")
        for plan in _PLANS:
            path = self.weight_paths[plan]
            h = getattr(self, f"n_hidden_{plan}")
            print(f"  {plan:10s}: {path} ({h}h)")
        print()


@dataclass
class WeightConfigPair:
    """Paths and hidden sizes for pair strategy models (17-NN or 19-NN).

    Stores weight paths and hidden sizes as lists. For 17-NN: index 0 =
    purerace, indices 1-16 = ordered contact pairs. For 19-NN: same plus
    index 17 = player backgame, index 18 = opponent backgame.
    """

    paths: list[str]         # 17 or 19 weight file paths
    hiddens: list[int]       # 17 or 19 hidden sizes
    strategy_type: str = "pair"  # "pair" or "backgame_pair"
    routing: dict[str, int | tuple[int, ...]] | None = None

    @property
    def weight_args(self) -> tuple[list[str], list[int]]:
        """(weight_paths, hidden_sizes) for passing to C++ pair bindings."""
        return (self.paths, self.hiddens)

    @property
    def weight_paths_list(self) -> list[str]:
        """Weight paths as a list (for unified C++ factory)."""
        return self.paths

    @property
    def hidden_sizes_list(self) -> list[int]:
        """Hidden sizes as a list (for unified C++ factory)."""
        return self.hiddens

    @property
    def plan_names(self) -> tuple[str, ...]:
        """Tuple of plan names matching this config's length."""
        n = len(self.paths)
        if self.strategy_type == "backgame_pair_phased":
            if n == 24:
                return _BACKGAME_PAIR_PLANS_PHASED_MASSIVE
            return (_BACKGAME_PAIR_PLANS_PHASED_SNAKE if n == 23
                    else _BACKGAME_PAIR_PLANS_PHASED)
        if n == 21:
            return _BACKGAME_PAIR_PLANS_HYBRID
        if n == 20:
            return _BACKGAME_PAIR_PLANS_CATEGORIZED
        return _BACKGAME_PAIR_PLANS if n == 19 else _PAIR_PLANS

    @property
    def weight_paths(self) -> dict[str, str]:
        """Dict mapping pair name to weight file path."""
        return {name: path for name, path in zip(self.plan_names, self.paths)}

    @classmethod
    def from_model(cls, name: str) -> WeightConfigPair:
        """Build from a registered pair model name.

        Handles NN sharing via canonical_map: aliased indices use the
        canonical plan's weight file path.
        """
        if name not in MODELS:
            raise KeyError(f"Unknown model {name!r}")
        cfg = MODELS[name]
        plans_type = cfg.get("plans")
        if plans_type not in ("pair", "backgame_pair", "backgame_pair_categorized",
                              "backgame_pair_phased"):
            raise ValueError(f"Model {name!r} is not a pair model")
        # The pattern-formatted names: 19 for the backgame pair; 17 for the
        # plain pair AND the categorized trio (whose backgame NNs come in via
        # extra_backgame, like Stage 10's).
        plan_names = _BACKGAME_PAIR_PLANS if plans_type == "backgame_pair" else _PAIR_PLANS
        hidden = list(cfg["hidden"])
        pattern = cfg["pattern"]
        models_dir = _models_dir()
        canonical_map = cfg.get("canonical_map", list(range(len(plan_names))))
        overrides = cfg.get("overrides", {})  # plan name -> explicit weight filename
        paths = []
        for i, plan in enumerate(plan_names):
            if plan in overrides:
                paths.append(os.path.join(models_dir, overrides[plan]))
            else:
                canonical_plan = plan_names[canonical_map[i]]
                paths.append(os.path.join(models_dir, pattern.format(plan=canonical_plan)))
        # Pip-routed hybrid models append extra backgame NNs (indices 19, 20).
        for extra in cfg.get("extra_backgame", []):
            paths.append(os.path.join(models_dir, extra))
        # The categorized model is still the C++ BackgameAwarePairStrategy
        # (it branches on the path count), so it dispatches as backgame_pair;
        # the phased layout shares the hybrid's count, so it keeps its own
        # strategy type and the C++ constructor takes a flag.
        strategy_type = ("backgame_pair"
                         if plans_type == "backgame_pair_categorized"
                         else plans_type)
        routing = cfg.get("routing")
        return cls(paths=paths, hiddens=hidden, strategy_type=strategy_type,
                   routing=dict(routing) if routing is not None else None)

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
