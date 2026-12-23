# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Hendrik Reh
"""The self-play scripts report the result of the transcript they write."""

import re
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def scripts_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))


def points_won(text: str) -> int:
    return sum(int(n) for n in re.findall(r"Wins (\d+) point", text))


def test_games_report_the_transcript_result(tmp_path, capsys):
    from run_sage_vs_sage_games import run_sage_vs_sage_games

    paths = run_sage_vs_sage_games(1, 3, "1P", workers=1, out_dir=tmp_path)
    assert [p.name for p in paths] == ["seed_1.txt", "seed_2.txt", "seed_3.txt"]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    for path, line in zip(paths, lines, strict=True):
        text = path.read_text(encoding="utf-8")
        assert "0 point match" in text
        reported = re.search(r"level=1P: P[12] (?:single|gammon|backgammon) \(([+-]\d+)\)", line)
        assert reported and abs(int(reported[1])) == points_won(text)


def test_match_reports_the_transcript_score(tmp_path, capsys):
    from run_sage_vs_sage_match import run_sage_vs_sage_match

    (path,) = run_sage_vs_sage_match(3, 1, "1P", initial_seed=2, workers=1, out_dir=tmp_path)
    assert path.name == "match_seed_2.txt"
    text = path.read_text(encoding="utf-8")
    reported = re.search(r"match=3pt: P1 (\d)-(\d) P2 in (\d+) games", capsys.readouterr().out)
    assert reported
    score1, score2, games = map(int, reported.groups())
    assert max(score1, score2) == 3
    assert score1 + score2 == points_won(text)
    assert len(re.findall(r"^\s*Game \d+", text, re.M)) == games


@pytest.mark.parametrize("args", [(1, 0, "1P"), (1, 1, "1P", 0)])
def test_games_reject_empty_runs(args, tmp_path):
    from run_sage_vs_sage_games import run_sage_vs_sage_games

    with pytest.raises(ValueError, match="must be positive"):
        run_sage_vs_sage_games(*args, out_dir=tmp_path)
