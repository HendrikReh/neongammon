# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Tests for neongammon.xg_file — XG archive container + record access.

These validate against real batch-analyzed .xg files in data/money_benchmark/xg
(local build artifacts). All tests are skipped when that data is not present.
"""

import json
import struct
import sys
from pathlib import Path

import pytest

from neongammon import xg_file

_ROOT = Path(__file__).resolve().parent.parent

_XG_DIR = _ROOT / "data" / "money_benchmark" / "xg"
_STAGE1 = _ROOT / "data" / "money_benchmark" / "build" / "stage1"
_SAMPLE = _XG_DIR / "seed_1_pp.xg"

_EXTERNAL_XG = [
    pytest.mark.external_data,
    pytest.mark.skipif(not _SAMPLE.exists(),
                       reason="money benchmark XG data not present"),
]


def _make_synthetic_xg_bytes() -> tuple[bytes, bytes, bytes]:
    """Build a valid in-memory .xg archive (prefix, temp.xg, archive bytes)."""
    prefix = bytearray(xg_file.RICH_HEADER_SIZE)
    struct.pack_into("<I", prefix, 0, xg_file.MAGIC_RGMH)

    # Record 0: tsHeaderMatch
    hdr = bytearray(xg_file.TSAVEREC_SIZE)
    hdr[8] = xg_file.TS_HEADER_MATCH
    struct.pack_into("<i", hdr, xg_file._HDR_MATCH_LENGTH, 99999)
    hdr[xg_file._HDR_JACOBY] = 1
    hdr[xg_file._HDR_BEAVER] = 1
    struct.pack_into("<ii", hdr, xg_file._HDR_VERSION, 30, xg_file.MAGIC_DMLI)

    # Record 1: tsCube (starting position, Double = -2 initially)
    cube_tpl = bytearray(xg_file.TSAVEREC_SIZE)
    cube_tpl[8] = xg_file.TS_CUBE
    struct.pack_into("<i", cube_tpl, xg_file._CUBE_ACTIF, 1)
    struct.pack_into("<i", cube_tpl, xg_file._CUBE_DOUBLE, -2)
    struct.pack_into("<i", cube_tpl, xg_file._CUBE_TAKE, -1)
    board = [0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5,
             5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]
    struct.pack_into("<26b", cube_tpl, xg_file._CUBE_POSITION, *board)

    # Record 2: tsMove
    move_rec = bytearray(xg_file.TSAVEREC_SIZE)
    move_rec[8] = xg_file.TS_MOVE
    struct.pack_into("<i", move_rec, xg_file._MOVE_ACTIF, 1)
    struct.pack_into("<ii", move_rec, xg_file._MOVE_DICE, 3, 1)
    struct.pack_into("<26b", move_rec, xg_file._MOVE_POSITION_I, *board)

    # Record 3: tsFooterMatch
    ftr = bytearray(xg_file.TSAVEREC_SIZE)
    ftr[8] = xg_file.TS_FOOTER_MATCH

    tempxg = bytes(hdr + cube_tpl + move_rec + ftr)
    arch = xg_file.XgArchive(bytes(prefix), [])
    arch.set("temp.xg", tempxg)
    arch.set("temp.xgi", xg_file.rebuild_xgi(tempxg))
    return bytes(prefix), tempxg, arch.to_bytes()


def test_synthetic_archive_roundtrip_and_mutations(tmp_path):
    """In-memory XgArchive roundtrip, record parsing, timedelay marks, and build_cube_record."""
    prefix, tempxg, raw = _make_synthetic_xg_bytes()
    arch = xg_file.XgArchive.from_bytes(raw)
    assert arch.prefix == prefix
    assert [e.name for e in arch.entries] == ["temp.xg", "temp.xgi"]
    assert arch.get("temp.xg") == tempxg
    assert arch.get("temp.xgi") == xg_file.rebuild_xgi(tempxg)
    assert arch.get("nonexistent.xg") is None

    # Save to disk and reload via XgArchive.load (verifies CRC + registry).
    out = tmp_path / "synthetic.xg"
    arch.save(out)
    arch2 = xg_file.XgArchive.load(out)
    assert arch2.get("temp.xg") == tempxg

    # Verify record iteration and header parsing.
    recs = list(xg_file.iter_records(tempxg))
    assert [rt for _, rt in recs] == [
        xg_file.TS_HEADER_MATCH,
        xg_file.TS_CUBE,
        xg_file.TS_MOVE,
        xg_file.TS_FOOTER_MATCH,
    ]
    hdr = xg_file.parse_header(tempxg, 0)
    assert hdr["version"] == 30
    assert hdr["match_length"] == 99999
    assert hdr["jacoby"] and hdr["beaver"]
    assert hdr["tot_timedelay_move"] == 0 and hdr["tot_timedelay_cube"] == 0

    # Mark move and cube timedelay flags, update header totals, and roundtrip.
    mut = bytearray(tempxg)
    cube_off = recs[1][0]
    move_off = recs[2][0]
    xg_file.set_cube_timedelay(mut, cube_off, marked=True)
    xg_file.set_move_timedelay(mut, move_off, 0b101)
    xg_file.set_header_timedelay_totals(mut, 0, 1, 1)
    arch2.set("temp.xg", bytes(mut))
    arch2.set("temp.xgi", xg_file.rebuild_xgi(mut))
    reloaded = xg_file.XgArchive.from_bytes(arch2.to_bytes())
    t2 = reloaded.get("temp.xg")
    assert xg_file.parse_cube_record(t2, cube_off)["timedelay"] is True
    assert xg_file.parse_move_record(t2, move_off)["timedelay"] == 0b101
    hdr2 = xg_file.parse_header(t2, 0)
    assert hdr2["tot_timedelay_move"] == 1 and hdr2["tot_timedelay_cube"] == 1

    # Verify build_cube_record overwrites template Double/Take/CubeB cleanly.
    cube_tpl = tempxg[cube_off:cube_off + xg_file.TSAVEREC_SIZE]
    assert xg_file.parse_cube_record(cube_tpl, 0)["double"] == -2
    board = [0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5,
             5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]
    built = xg_file.parse_cube_record(xg_file.build_cube_record(cube_tpl, board), 0)
    assert (built["double"], built["take"], built["cube_b"]) == (0, -1, 0)
    assert tuple(built["mover_board"]) == tuple(board)


def test_synthetic_archive_rejects_corrupt_inputs():
    """XgArchive.from_bytes rejects truncated, bad-magic, and CRC-corrupted archives."""
    _, _, valid = _make_synthetic_xg_bytes()

    with pytest.raises(ValueError, match="too small"):
        xg_file.XgArchive.from_bytes(b"short")

    bad_magic = bytearray(valid)
    bad_magic[0:4] = b"NOPE"
    with pytest.raises(ValueError, match="bad magic"):
        xg_file.XgArchive.from_bytes(bytes(bad_magic))

    bad_crc = bytearray(valid)
    bad_crc[xg_file.RICH_HEADER_SIZE] ^= 0xFF
    with pytest.raises(ValueError, match="CRC mismatch"):
        xg_file.XgArchive.from_bytes(bytes(bad_crc))


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_archive_roundtrip_unmodified(tmp_path):
    arch = xg_file.XgArchive.load(_SAMPLE)
    out = tmp_path / "copy.xg"
    arch.save(out)
    arch2 = xg_file.XgArchive.load(out)  # implies trailer CRC verified
    assert [e.name for e in arch2.entries] == [e.name for e in arch.entries]
    for e1, e2 in zip(arch.entries, arch2.entries):
        assert e1.data() == e2.data()
        assert e1.crc == e2.crc
    assert arch2.prefix == arch.prefix


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_archive_replace_entry_roundtrip(tmp_path):
    arch = xg_file.XgArchive.load(_SAMPLE)
    tempxg = arch.get("temp.xg")
    arch.set("temp.xg", tempxg)  # re-set identical content -> recompressed
    out = tmp_path / "reset.xg"
    arch.save(out)
    arch2 = xg_file.XgArchive.load(out)
    assert arch2.get("temp.xg") == tempxg
    assert arch2.get("temp.xgi") == arch.get("temp.xgi")


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_header_and_xgi():
    arch = xg_file.XgArchive.load(_SAMPLE)
    tempxg = arch.get("temp.xg")
    hdr = xg_file.parse_header(tempxg, 0)
    assert hdr["version"] == 30
    assert hdr["match_length"] == 99999  # money session
    assert hdr["jacoby"] and hdr["beaver"]
    assert hdr["tot_timedelay_move"] == 0
    assert xg_file.rebuild_xgi(tempxg) == arch.get("temp.xgi")


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_all_stage1_decisions_locate():
    """Every captured decision of the game must be findable by content."""
    sys.path.insert(0, str(_ROOT / "scripts"))
    import xg_batch_common as xbc

    stage1 = json.loads((_STAGE1 / "seed_1.json").read_text(encoding="utf-8"))
    arch = xg_file.XgArchive.load(_SAMPLE)
    index = xbc.GameFileIndex(arch.get("temp.xg"))
    missing = []
    for d in stage1["decisions"]:
        off = index.find(d["kind"], d["board"], d.get("dice") or ())
        if off is None:
            missing.append((d["kind"], d.get("turn")))
    assert not missing, f"unlocated decisions: {missing}"


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_move_record_fields_match_xg_compare():
    """Record-level equities must agree with the xg_compare turn parser."""
    from neongammon.xg_compare import parse_xg_game

    raw = _SAMPLE.read_bytes()
    turns = [t for t in parse_xg_game(raw) if t.get("checker_analysis")]
    arch = xg_file.XgArchive.load(_SAMPLE)
    tempxg = arch.get("temp.xg")
    move_recs = [xg_file.parse_move_record(tempxg, off)
                 for off, t in xg_file.iter_records(tempxg) if t == xg_file.TS_MOVE]
    with_analysis = [r for r in move_recs if r["n_moves"] > 0]
    assert len(with_analysis) == len(turns)
    for rec, turn in zip(with_analysis, turns):
        ca = turn["checker_analysis"]
        assert len(ca) == rec["n_moves"]
        for m_rec, m_turn in zip(rec["moves"], ca):
            assert m_rec["eval"][6] == pytest.approx(m_turn["equity"], abs=1e-6)


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_mark_and_reload(tmp_path):
    arch = xg_file.XgArchive.load(_SAMPLE)
    tempxg = bytearray(arch.get("temp.xg"))

    move_offs = [off for off, t in xg_file.iter_records(tempxg) if t == xg_file.TS_MOVE]
    cube_offs = [off for off, t in xg_file.iter_records(tempxg) if t == xg_file.TS_CUBE]
    baseline_move = xg_file.parse_move_record(tempxg, move_offs[0])
    assert baseline_move["timedelay"] == 0

    xg_file.set_move_timedelay(tempxg, move_offs[0], 0b101)   # moves 0 and 2
    xg_file.set_cube_timedelay(tempxg, cube_offs[0], marked=True)
    xg_file.set_header_timedelay_totals(tempxg, 0, 1, 1)
    arch.set("temp.xg", bytes(tempxg))
    arch.set("temp.xgi", xg_file.rebuild_xgi(tempxg))
    out = tmp_path / "marked.xg"
    arch.save(out)

    arch2 = xg_file.XgArchive.load(out)
    t2 = arch2.get("temp.xg")
    rec = xg_file.parse_move_record(t2, move_offs[0])
    assert rec["timedelay"] == 0b101 and rec["timedelay_done"] == 0
    crec = xg_file.parse_cube_record(t2, cube_offs[0])
    assert crec["timedelay"] and not crec["timedelay_done"]
    hdr = xg_file.parse_header(t2, 0)
    assert hdr["tot_timedelay_move"] == 1 and hdr["tot_timedelay_cube"] == 1

    # nothing else in the record changed
    rec_before = bytes(tempxg[move_offs[0]:move_offs[0] + xg_file.TSAVEREC_SIZE])
    rec_after = t2[move_offs[0]:move_offs[0] + xg_file.TSAVEREC_SIZE]
    assert rec_before == rec_after  # tempxg already carries the marks
    # and untouched records are byte-identical to the original file
    orig = xg_file.XgArchive.load(_SAMPLE).get("temp.xg")
    assert t2[move_offs[1]:move_offs[1] + xg_file.TSAVEREC_SIZE] == \
        orig[move_offs[1]:move_offs[1] + xg_file.TSAVEREC_SIZE]


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_cube_record_sanity():
    arch = xg_file.XgArchive.load(_SAMPLE)
    tempxg = arch.get("temp.xg")
    recs = [xg_file.parse_cube_record(tempxg, off)
            for off, t in xg_file.iter_records(tempxg) if t == xg_file.TS_CUBE]
    analyzed = [r for r in recs if r["analyze_c"] >= 0 and any(r["eval_nd"])]
    assert analyzed, "expected at least one analyzed cube record"
    for r in analyzed:
        assert r["equity_dp"] == pytest.approx(1.0)
        probs = xg_file.xg_eval_to_probs(r["eval_nd"])
        assert 0.0 <= probs[0] <= 1.0
        assert r["rollout_index"] == -1  # no rollouts in batch-analyze output


def test_rollout_context_layout_constants():
    """TRolloutContext layout: last field group must land exactly at 2184 bytes."""
    # Synthetic buffer: place recognizable values at computed offsets and read back.
    buf = bytearray(xg_file.ROLLOUT_CONTEXT_SIZE)
    struct.pack_into('<i', buf, 84, 1296)          # rolled
    struct.pack_into('<7f', buf, 2028, *([0.1] * 6 + [0.25]))  # result_nd
    struct.pack_into('<f', buf, 2132, 123.5)       # duration
    struct.pack_into('<i', buf, 2140, 648)         # rolled2
    struct.pack_into('<HH', buf, 2170, 2, 10)      # ver 2.10
    ctx = xg_file.parse_rollout_context(bytes(buf), 0)
    assert ctx["rolled"] == 1296
    assert ctx["result_nd"][6] == pytest.approx(0.25)
    assert ctx["duration"] == pytest.approx(123.5)
    assert ctx["rolled2"] == 648
    assert (ctx["ver_maj"], ctx["ver_min"]) == (2, 10)


def _cube_template():
    """A real tsCube record to clone (these carry Double = -2 in practice)."""
    tempxg = xg_file.XgArchive.load(_SAMPLE).get("temp.xg")
    for off, rt in xg_file.iter_records(tempxg):
        if rt == xg_file.TS_CUBE:
            return tempxg[off:off + xg_file.TSAVEREC_SIZE]
    pytest.skip("no tsCube record in sample")


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_cube_double_field_gates_whether_xg_analyzes():
    """Double = -2 ("no cube access") means XG never analyzes the record.

    Measured over data/money_benchmark/xg: every -2 record comes back
    unanalyzed, every 0/1 record comes back analyzed. This is why
    build_cube_record must WRITE the field rather than inherit it.
    """
    seen = {}
    for path in sorted(_XG_DIR.glob("seed_*.xg"))[:20]:
        tempxg = xg_file.XgArchive.load(path).get("temp.xg")
        for off, rt in xg_file.iter_records(tempxg):
            if rt != xg_file.TS_CUBE:
                continue
            r = xg_file.parse_cube_record(tempxg, off)
            analyzed = r["flag_double"] != -100
            seen.setdefault(r["double"], set()).add(analyzed)
    assert -2 in seen and seen[-2] == {False}, seen
    assert 0 in seen and seen[0] == {True}, seen


@_EXTERNAL_XG[0]
@_EXTERNAL_XG[1]
def test_build_cube_record_writes_double_take_cube_b():
    """The template's Double/Take/CubeB must never leak into a built record."""
    template = _cube_template()
    assert xg_file.parse_cube_record(template, 0)["double"] == -2, \
        "expected a template carrying the -2 that used to be inherited"
    board = [0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5,
             5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]

    default = xg_file.parse_cube_record(
        xg_file.build_cube_record(template, board), 0)
    assert (default["double"], default["take"], default["cube_b"]) == (0, -1, 0)
    assert tuple(default["mover_board"]) == tuple(board)

    doubled = xg_file.parse_cube_record(
        xg_file.build_cube_record(template, board, double=1, take=1, cube_b=1), 0)
    assert (doubled["double"], doubled["take"], doubled["cube_b"]) == (1, 1, 1)

    filler = xg_file.parse_cube_record(
        xg_file.build_cube_record(template, board, double=-2), 0)
    assert filler["double"] == -2
