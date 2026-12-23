# SPDX-License-Identifier: MPL-2.0
"""Regression tests for #156: weight SHA-256 verification, parameter coercion,
XgArchive hardening, and gnubg.py edge cases."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import struct
from unittest.mock import patch
import zlib

import numpy as np
import pytest

from neongammon import (
    BgBotAnalyzer,
    BatchModels,
    GnuBgAnalyzer,
    PRODUCTION_MODEL,
    STARTING_BOARD,
    WeightConfig,
    batch_checker_play,
    batch_cube_action_nply,
    batch_evaluate,
    batch_post_move_evaluate,
    gnubg,
    xg_file,
)
from neongammon._primitives import (
    _normalize_cube_context,
    _validate_crawford_context,
    _validate_dice,
)
from neongammon.sl_train import read_weights, write_weights
from neongammon.weights import (
    BUNDLED_ASSET_SHA256,
    bearoff_db_path,
    default_weights,
    verify_file_sha256,
)


# ---------------------------------------------------------------------------
# 1. Weight SHA-256 verification & legacy weight trailing-byte rejection
# ---------------------------------------------------------------------------


def test_bundled_weights_and_bearoff_db_pass_sha256_verification():
    assert len(BUNDLED_ASSET_SHA256) == 23  # 21 stage11r weights + stage13 .dcfn + bearoff_1sided.db
    default_weights().validate(verify_hashes=True)
    WeightConfig.from_model("stage13").validate(verify_hashes=True)
    db = bearoff_db_path()
    assert db is not None
    verify_file_sha256(db)


def test_tampered_bundled_weight_byte_fails_sha256_verification(tmp_path):
    cfg = default_weights()
    orig_path = Path(cfg.paths[0])
    tampered = tmp_path / orig_path.name
    data = bytearray(orig_path.read_bytes())
    data[-1] ^= 0x01
    tampered.write_bytes(data)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file_sha256(tampered)

    bad_cfg = WeightConfig.from_model(PRODUCTION_MODEL)
    bad_cfg.paths[0] = str(tampered)
    # Without verify_hashes, existence check passes.
    bad_cfg.validate(verify_hashes=False)
    # With verify_hashes=True, tampered byte is caught.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bad_cfg.validate(verify_hashes=True)


def test_legacy_unversioned_weights_reject_trailing_garbage(tmp_path):
    w_h = np.zeros((4, 196), dtype=np.float32)
    b_h = np.zeros(4, dtype=np.float32)
    w_o = np.zeros((5, 4), dtype=np.float32)
    b_o = np.zeros(5, dtype=np.float32)
    path = tmp_path / "legacy.weights"
    write_weights(str(path), w_h, b_h, w_o, b_o, versioned=False)

    # Exact size loads cleanly.
    read_weights(str(path))

    # Appending even a single trailing byte must fail.
    bad = tmp_path / "legacy_trailing.weights"
    bad.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="size does not match"):
        read_weights(str(bad))


# ---------------------------------------------------------------------------
# 2. Silent parameter coercion fixes
# ---------------------------------------------------------------------------


def test_rollout_cube_action_rejects_incl_2ply_details():
    analyzer = BgBotAnalyzer(
        weights=WeightConfig.from_model("stage11r"),
        eval_level="rollout",
        n_trials=36,
        truncation_depth=5,
        decision_ply=1,
        parallel_threads=1,
    )
    with pytest.raises(ValueError, match="incl_2ply_details"):
        analyzer.cube_action(STARTING_BOARD, incl_2ply_details=True)
    with pytest.raises(ValueError, match="incl_2ply_details"):
        analyzer.roll_luck(STARTING_BOARD, 3, 1)


def test_batch_models_accepts_pathlike_bearoff_db():
    db = bearoff_db_path()
    assert db is not None
    models = BatchModels(bearoff_db=Path(db))
    assert models._db_path == db
    assert models.bearoff_db is not None

    with pytest.raises(TypeError, match="bearoff_db"):
        BatchModels(bearoff_db=123)  # type: ignore[arg-type]


@pytest.mark.parametrize("d1,d2", [(True, 1), (3, False), (0, 3), (3, 7), (1.5, 2), ("3", 1)])
def test_bool_and_invalid_dice_rejected(d1, d2):
    with pytest.raises(ValueError, match="die"):
        _validate_dice(d1, d2)

    analyzer = BgBotAnalyzer(eval_level="1ply", parallel_threads=1)
    with pytest.raises(ValueError, match="die"):
        analyzer.checker_play(STARTING_BOARD, d1, d2)

    with pytest.raises(ValueError, match="die"):
        batch_checker_play(
            [{"board": STARTING_BOARD, "die1": d1, "die2": d2}],
            eval_level="1ply",
            n_threads=1,
        )


@pytest.mark.parametrize("bad_flag", [0, 1, "false", "true", None])
def test_non_bool_cube_flags_rejected(bad_flag):
    with pytest.raises(ValueError, match="jacoby must be a bool"):
        _normalize_cube_context(1, jacoby=bad_flag)
    with pytest.raises(ValueError, match="beaver must be a bool"):
        _normalize_cube_context(1, beaver=bad_flag)
    with pytest.raises(ValueError, match="is_crawford must be a bool"):
        _validate_crawford_context(1, 3, 1, "centered", is_crawford=bad_flag)

    # Match play must still reject non-bool jacoby/beaver rather than silently coercing.
    with pytest.raises(ValueError, match="jacoby must be a bool"):
        _normalize_cube_context(1, away1=3, away2=3, jacoby=bad_flag)
    with pytest.raises(ValueError, match="beaver must be a bool"):
        _normalize_cube_context(1, away1=3, away2=3, beaver=bad_flag)

    # Batch entry points reject non-bool flags at both top-level and per-row.
    with pytest.raises(ValueError, match="jacoby must be a bool"):
        batch_evaluate([{"board": STARTING_BOARD}], jacoby=bad_flag)
    with pytest.raises(ValueError, match="beaver must be a bool"):
        batch_evaluate([{"board": STARTING_BOARD}], beaver=bad_flag)
    with pytest.raises(ValueError, match="jacoby must be a bool"):
        batch_evaluate([{"board": STARTING_BOARD, "jacoby": bad_flag}])
    with pytest.raises(ValueError, match="jacoby must be a bool"):
        batch_post_move_evaluate([{"board": STARTING_BOARD}], jacoby=bad_flag)
    with pytest.raises(ValueError, match="beaver must be a bool"):
        batch_cube_action_nply([{"board": STARTING_BOARD}], eval_level="1ply", beaver=bad_flag)
    with pytest.raises(ValueError, match="jacoby must be a bool"):
        batch_checker_play(
            [{"board": STARTING_BOARD, "die1": 3, "die2": 1}],
            eval_level="1ply",
            jacoby=bad_flag,
        )


def test_batch_checker_play_returns_json_serializable_python_ints():
    np_board = np.asarray(STARTING_BOARD, dtype=np.int64)
    results = batch_checker_play(
        [{"board": np_board, "die1": np.int64(3), "die2": np.int64(1)}],
        eval_level="1ply",
        n_threads=1,
    )
    assert len(results) == 1
    res = results[0]
    assert type(res.die1) is int
    assert type(res.die2) is int
    assert all(type(v) is int for v in res.board)
    assert all(type(v) is int for m in res.moves for v in m.board)
    # Must serialize cleanly without TypeError on numpy.int64 scalars.
    encoded = json.dumps(asdict(res))
    assert encoded


# ---------------------------------------------------------------------------
# 3. XgArchive bounds, CRC, decompression cap, and filename length
# ---------------------------------------------------------------------------


def _build_raw_xg(entries_spec: list[tuple[bytes, int, int, int, int, bool]], blobs: bytes) -> bytes:
    """Build a raw .xg container with custom registry fields and valid archive CRC."""
    prefix = bytearray(xg_file.RICH_HEADER_SIZE)
    struct.pack_into("<I", prefix, 0, xg_file.MAGIC_RGMH)

    registry = bytearray()
    for name_b, osize, csize, start, fcrc, compressed in entries_spec:
        rec = bytearray(xg_file.REGISTRY_ENTRY_SIZE)
        rec[0] = len(name_b)
        rec[1:1 + len(name_b)] = name_b
        struct.pack_into("<iiii", rec, 512, osize, csize, start, fcrc)
        rec[528] = 0 if compressed else 1
        registry += rec

    reg_comp = zlib.compress(bytes(registry))
    stream = blobs + reg_comp
    trailer = struct.pack(
        "<iiiii",
        xg_file._crc32_signed(stream),
        len(entries_spec),
        1,
        len(reg_comp),
        len(blobs),
    )
    trailer += bytes([1]) + bytes(xg_file.ARCHIVE_TRAILER_SIZE - len(trailer) - 1)
    return bytes(prefix) + stream + trailer


@pytest.mark.parametrize(
    "osize,csize,start",
    [
        (4, 4, -1),                                # negative start
        (4, -1, 0),                                # negative csize
        (4, 100, 0),                               # start + csize > data_size
        (-1, 4, 0),                                # negative osize
        (xg_file.MAX_ENTRY_BYTES + 1, 4, 0),       # osize > MAX_ENTRY_BYTES
    ],
)
def test_xg_archive_from_bytes_rejects_out_of_bounds_entry(osize, csize, start):
    blob = zlib.compress(b"test")
    raw = _build_raw_xg([(b"temp.xg", osize, csize, start, 0, True)], blob)
    with pytest.raises(ValueError, match="out-of-bounds|out of range"):
        xg_file.XgArchive.from_bytes(raw)


def test_xg_archive_entry_data_rejects_zip_bomb_and_crc_mismatch():
    # Zip bomb: claims osize=16, actually decompresses to 4096 bytes.
    payload = b"A" * 4096
    blob = zlib.compress(payload)
    entry_bomb = xg_file.ArchiveEntry(
        name="bomb.xg",
        osize=16,
        crc=xg_file._crc32_signed(payload[:16]),
        blob=blob,
        compressed=True,
    )
    with pytest.raises(ValueError, match="exceeds declared size"):
        entry_bomb.data()

    # Shorter than declared osize.
    short_payload = b"hello"
    entry_short = xg_file.ArchiveEntry(
        name="short.xg",
        osize=100,
        crc=xg_file._crc32_signed(short_payload),
        blob=zlib.compress(short_payload),
        compressed=True,
    )
    with pytest.raises(ValueError, match="size mismatch"):
        entry_short.data()

    # Valid size, wrong CRC.
    good_payload = b"backgammon"
    entry_bad_crc = xg_file.ArchiveEntry(
        name="badcrc.xg",
        osize=len(good_payload),
        crc=xg_file._crc32_signed(good_payload) ^ 1,
        blob=zlib.compress(good_payload),
        compressed=True,
    )
    with pytest.raises(ValueError, match="CRC mismatch"):
        entry_bad_crc.data()


def test_xg_archive_to_bytes_rejects_overlong_entry_name():
    prefix = bytearray(xg_file.RICH_HEADER_SIZE)
    struct.pack_into("<I", prefix, 0, xg_file.MAGIC_RGMH)
    arch = xg_file.XgArchive(bytes(prefix), [])
    arch.set("a" * 256, b"payload")
    with pytest.raises(ValueError, match="exceeds 255 bytes"):
        arch.to_bytes()


def test_xg_archive_corrupt_zlib_with_valid_crc_raises_value_error():
    """Issue #177: corrupt zlib inside a valid-CRC archive raises ValueError, not zlib.error."""
    # 1. Corrupt compressed entry blob with valid outer archive CRC.
    bad_blob = b"\x78\x9c\xff\xff\xff\xff"
    raw_bad_entry = _build_raw_xg(
        [(b"temp.xg", 16, len(bad_blob), 0, 0, True)],
        bad_blob,
    )
    arch = xg_file.XgArchive.from_bytes(raw_bad_entry)
    with pytest.raises(ValueError, match="corrupt zlib stream"):
        arch.entries[0].data()

    # 2. Corrupt compressed archive registry with valid outer archive CRC.
    prefix = bytearray(xg_file.RICH_HEADER_SIZE)
    struct.pack_into("<I", prefix, 0, xg_file.MAGIC_RGMH)
    bad_reg = b"\x78\x9c\xff\xff\xff\xff"
    trailer = struct.pack(
        "<iiiii",
        xg_file._crc32_signed(bad_reg),
        1,
        1,
        len(bad_reg),
        0,
    )
    trailer += bytes([1]) + bytes(xg_file.ARCHIVE_TRAILER_SIZE - len(trailer) - 1)
    raw_bad_reg = bytes(prefix) + bad_reg + trailer
    with pytest.raises(ValueError, match="corrupt archive registry zlib stream"):
        xg_file.XgArchive.from_bytes(raw_bad_reg)


def test_data_loaders_validate_malformed_bm_and_empty_training_shapes(tmp_path):
    """Issue #177: validate .bm token counts/dice and empty training array shapes."""
    from neongammon import data

    bm_short = tmp_path / "short.bm"
    bm_short.write_text("m 4HPwATDgc/ABMA 3 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed benchmark line"):
        data.load_benchmark_file(str(bm_short))
    with pytest.raises(ValueError, match="Malformed benchmark line"):
        data.load_benchmark_scenarios_by_indices(str(bm_short), [0])

    bm_bad_dice = tmp_path / "bad_dice.bm"
    valid_pos = "A" * 20
    bm_bad_dice.write_text(f"m {valid_pos} 7 1 {valid_pos} 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid dice"):
        data.load_benchmark_file(str(bm_bad_dice))

    empty_train = tmp_path / "empty.txt"
    empty_train.write_text("# comment only\n\n", encoding="utf-8")
    boards, targets = data.load_gnubg_training_data(str(empty_train))
    assert boards.shape == (0, 26)
    assert boards.dtype == np.int32
    assert targets.shape == (0, 5)
    assert targets.dtype == np.float32


@pytest.mark.parametrize(("bad_line", "message"), [
    (f"{'A' * 20} 0.5 0.1 0.0 0.1", "expected 6 fields, got 5"),
    (f"{'A' * 19} 0.5 0.1 0.0 0.1 0.0", "length 19"),
    (f"{'Z' * 20} 0.5 0.1 0.0 0.1 0.0", "characters must be in A..P"),
    (f"{'A' * 20} 0.5 0.1 0.0 0.1 x", "could not convert"),
])
def test_training_data_loader_names_the_malformed_line(tmp_path, bad_line, message):
    from neongammon import data

    good_line = f"{'A' * 20} 0.6 0.1 0.0 0.2 0.0"
    path = tmp_path / "train-data"
    path.write_text(f"# comment\n\n{good_line}\n", encoding="utf-8")
    boards, targets = data.load_gnubg_training_data(str(path))
    assert boards.shape == (1, 26)
    assert targets[0] == pytest.approx([0.4, 0.2, 0.0, 0.1, 0.0])

    path.write_text(f"# comment\n\n{good_line}\n{bad_line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="train-data:4: malformed training line") as error:
        data.load_gnubg_training_data(str(path))
    assert message in str(error.value)


# ---------------------------------------------------------------------------
# 4. gnubg.py edge cases
# ---------------------------------------------------------------------------


def test_gnubg_rejects_all_zero_board():
    empty = [0] * 26
    analyzer = GnuBgAnalyzer(eval_level="1ply")
    with pytest.raises(ValueError, match="0 checkers for both sides"):
        analyzer.cube_action(empty)
    with pytest.raises(ValueError, match="0 checkers for both sides"):
        analyzer.post_move_analytics(empty)
    with pytest.raises(ValueError, match="0 checkers for both sides"):
        analyzer.checker_play(empty, 3, 1)


def test_gnubg_cube_action_propagates_is_beaver():
    sample_output = """\
Evaluator:      CONTACT

        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.410   0.100   0.005   0.150   0.008   -0.233    -0.310

Cube analysis
0-ply cubeless equity -0.233
  0.410 0.100 0.005 - 0.590 0.150 0.008
Cubeful equities:
1. No double           -0.310
2. Double, beaver      -0.250  (+0.060)
3. Double, pass        +1.000  (+1.310)
Proper cube action: Double, beaver
"""
    analyzer = GnuBgAnalyzer(eval_level="1ply")
    with patch.object(gnubg, "_run_gnubg", return_value=sample_output):
        res = analyzer.cube_action(STARTING_BOARD)
    assert res.is_beaver is True
    assert res.should_double is True
    assert res.should_take is True
    assert res.optimal_action == "Double/Beaver"


def test_gnubg_cube_action_match_play_cannot_double_uses_met_dp():
    sample_output = """\
Evaluator:      CONTACT

        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.550   0.150   0.008   0.120   0.005   +0.133    +0.150
"""
    analyzer = GnuBgAnalyzer(eval_level="1ply")
    with patch.object(gnubg, "_run_gnubg", return_value=sample_output), patch.object(
        gnubg, "_match_dp_equity", return_value=0.875
    ) as mock_dp:
        res = analyzer.cube_action(
            STARTING_BOARD, cube_value=2, cube_owner="opponent", away1=3, away2=5
        )
    mock_dp.assert_called_once_with(3, 5, 2, False)
    assert res.should_double is False
    assert res.optimal_action == "No Double"
    assert res.equity_dp == pytest.approx(0.875)
