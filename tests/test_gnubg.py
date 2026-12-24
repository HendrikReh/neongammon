# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Tests for the GNUbg CLI interface (`neongammon.gnubg.GnuBgAnalyzer`)."""

import math
import os
import shutil
import unittest

import pytest

from neongammon.gnubg import (
    GnuBgAnalyzer,
    GnuBgPolicy,
    _board_simple_str,
    _flip_board,
    _flip_cube_owner,
    _parse_cube_section_full,
    _parse_eval_batch,
    _parse_eval_section,
    _parse_eval_single,
)
from neongammon.settings import gnubg_path

_GNUBG = gnubg_path()
_GNUBG_FOUND = bool(shutil.which(_GNUBG)) or os.path.isfile(_GNUBG)
_NO_GNUBG = f"GNUbg binary not found ({_GNUBG}); see neongammon.settings"


@pytest.mark.gnubg
@unittest.skipUnless(_GNUBG_FOUND, _NO_GNUBG)
class TestGnubgEndgame(unittest.TestCase):
    """Test simple endgame positions where the answer is known exactly."""

    def test_non_terminal_race(self):
        """Mover has 2 on 1-pt, opponent has 2 on their 1-pt (our pt 24).
        Opponent rolls next and bears off first -> mover P(win) = 0.0.
        """
        checkers = [0] * 26
        checkers[1] = 2     # mover: 2 on point 1
        checkers[24] = -2   # opponent: 2 on their 1-point

        result = GnuBgAnalyzer(eval_level="1ply").post_move_analytics(checkers)

        self.assertAlmostEqual(result.probs.win, 0.0, places=3,
                               msg="P(win) should be 0.0 (opponent bears off first)")
        self.assertAlmostEqual(result.cubeless_equity, -1.0, places=3)

    def test_near_race(self):
        """Mover has 2 on 1-pt. Opponent has 2 on their 2-pt (our pt 23)."""
        checkers = [0] * 26
        checkers[1] = 2     # mover: 2 on point 1
        checkers[23] = -2   # opponent: 2 on their 2-point (our pt 23)

        result = GnuBgAnalyzer(eval_level="1ply").post_move_analytics(checkers)

        self.assertLess(result.probs.win, 0.5,
                        msg="P(win) should be < 0.5 (opponent almost certain to bear off)")
        self.assertAlmostEqual(result.cubeless_equity, result.probs.equity, places=3)


# ---------------------------------------------------------------------------
# Shared test fixtures (boards and real GNUbg 1.08.003 captured outputs)
# ---------------------------------------------------------------------------

_STARTING_BOARD = [
    0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5,
    5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0,
]

# Race position (player trailing; flipped = player leading strongly).
_RACE_BOARD = [
    0, 0, 0, 0, 4, 3, 4, 2, 2, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, -5, -4, -3, -2, -1, 0, 0,
]

# Contact / blitz position with substantial gammon chances.
_BLITZ_BOARD = [
    2, 2, 2, 2, 3, 2, 2, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, -3, -3, -3, -2, -2, 0, 0,
]

# Player on bar with only point 24 open, points 18-23 made by opponent,
# remaining 14 checkers on point 1. Rolling 1-6 yields exactly 1 legal move
# (bar/24; the 6 cannot be played).
_SINGLE_MOVE_BOARD = [
    0, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, -5, -2, -2, -2, -2, -2, 0, 1,
]

# Player on bar with all 6 points 19-24 closed -> 0 legal moves on any roll.
_FORCED_PASS_BOARD = [
    0, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, -3, -2, -2, -2, -2, -2, -2, 1,
]

# Real captured GNUbg 1.08.003 outputs for binary-free parser unit tests.
_EVAL_MONEY_CENTERED_0PLY = """\
`user' is now on roll.
Position ID:\t2r0PAAB49zYAAA
Match ID:\tcAkAAAAAAAAA

Evaluator: \tRace


        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.253   0.000   0.000   0.000   0.000   -0.494    -0.757



Cube analysis
0-ply cubeless equity -0.494
  0.253 0.000 0.000 - 0.747 0.000 0.000
Cubeful equities:
1. No double           -0.757
2. Double, pass        +1.000  (+1.757)
3. Double, take        -1.585  (-0.828)
Proper cube action: No double, beaver (32.0%)
"""

_EVAL_MONEY_OPP_1PLY = """\
`user' is now on roll.
Position ID:\t2r0PAAB49zYAAA
Match ID:\tQgkAAAAAAAAE

Evaluator: \tRace


        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.253   0.000   0.000   0.000   0.000   -0.494    -0.793
 1 ply: 0.255   0.000   0.000   0.000   0.000   -0.491    -0.816
"""

_EVAL_MATCH_2A5A_BLITZ_0PLY = """\
`user' is now on roll.
Position ID:\ttrsDAGDbbgMAAA
Match ID:\tcAmgAAAAGAAE

Evaluator: \tContact


        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.944   0.486   0.011   0.000   0.000   +1.777    +1.731



Cube analysis
0-ply cubeless equity +1.777 (Money: +1.386)
  0.944 0.486 0.011 - 0.056 0.000 0.000
Cubeful equities:
1. No double           +1.731
2. Double, take        +2.436  (+0.705)
3. Double, pass        +1.000  (-0.731)
Proper cube action: Too good to double, pass (50.9%)
"""

_EVAL_MATCH_5A2A_PLAYER_REDOUBLE_1PLY = """\
`user' is now on roll.
Position ID:\t2r0PAAB49zYAAA
Match ID:\tUQmgADAAAAAE

Evaluator: \tRace


        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.253   0.000   0.000   0.000   0.000   -0.494    -0.214
 1 ply: 0.254   0.000   0.000   0.000   0.000   -0.492    -0.223



Cube analysis
1-ply cubeless equity -0.492 (Money: -0.492)
  0.254 0.000 0.000 - 0.746 0.000 0.000
Cubeful equities:
1. Double, take        -0.140
2. Double, pass        +1.000  (+1.140)
3. No double           -0.223  (-0.083)
Proper cube action: Redouble, take
"""

_EVAL_MATCH_CRAWFORD_1A3A = """\
`user' is now on roll.
Position ID:\ttrsDAGDbbgMAAA
Match ID:\t8AlgAAAAEAAE

Evaluator: \tContact


        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.944   0.486   0.011   0.000   0.000   +0.889    +0.889
"""

_EVAL_BEAROFF2_2PLY = """\
`user' is now on roll.
Position ID:\tWwAAwBYAAAAAAA
Match ID:\tcAkAAAAAAAAA

Evaluator: \tBearoff2

             Player       Opponent
Position          232           232

Effective pip count:
\tPlayer\tOpponent
EPC\t 22.137\t 22.137

        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.794   0.000   0.000   0.000   0.000   +0.589    +0.769
 1 ply: 0.794   0.000   0.000   0.000   0.000   +0.589    +0.769
 2 ply: 0.794   0.000   0.000   0.000   0.000   +0.589    +0.769



Cube analysis
2-ply cubeless equity +0.589
  0.794 0.000 0.000 - 0.206 0.000 0.000
Cubeful equities:
1. Double, pass        +1.000
2. Double, take        +1.162  (+0.162)
3. No double           +0.769  (-0.231)
Proper cube action: Double, pass
"""

_EVAL_BATCH_TWO_BOARDS = """\
 GNU Backgammon  Position ID: 2r0PAAB49zYAAA
                 Match ID   : QQmgADAAAAAE
`user' is now on roll.
Position ID:\t2r0PAAB49zYAAA
Match ID:\tQQmgADAAAAAE

Evaluator: \tRace


        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.253   0.000   0.000   0.000   0.000   -0.494    -0.494

 GNU Backgammon  Position ID: 4HPwATDgc/ABMA
                 Match ID   : QQmgADAAAAAE
`user' is now on roll.
Position ID:\t4HPwATDgc/ABMA
Match ID:\tQQmgADAAAAAE

Evaluator: \tContact


        Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
static: 0.521   0.154   0.008   0.130   0.007   +0.268    +0.268
"""


class TestGnubgCommandGeneration(unittest.TestCase):
    """Binary-free unit tests for GNUbg command construction & perspective flips."""

    def test_flip_cube_owner(self):
        self.assertEqual(_flip_cube_owner("player"), "opponent")
        self.assertEqual(_flip_cube_owner("opponent"), "player")
        self.assertEqual(_flip_cube_owner("centered"), "centered")
        with self.assertRaises(ValueError):
            _flip_cube_owner("invalid")

    def test_flip_board_involution(self):
        self.assertEqual(_flip_board(_flip_board(_RACE_BOARD)), _RACE_BOARD)
        self.assertEqual(_flip_board(_flip_board(_BLITZ_BOARD)), _BLITZ_BOARD)
        self.assertEqual(_flip_board(_flip_board(_SINGLE_MOVE_BOARD)), _SINGLE_MOVE_BOARD)

    def test_match_prefix_variants(self):
        # Money game
        self.assertEqual(GnuBgAnalyzer._match_prefix(0, 0, False), "new session\n")

        # Asymmetric match: player 2-away (score 3), opp 5-away (score 0)
        self.assertEqual(
            GnuBgAnalyzer._match_prefix(2, 5, False),
            "new match 5\nset score 0 3\n",
        )
        # Reversed: player 5-away (score 0), opp 2-away (score 3)
        self.assertEqual(
            GnuBgAnalyzer._match_prefix(5, 2, False),
            "new match 5\nset score 3 0\n",
        )

        # Crawford: 1-away vs 3-away -> NO set postcrawford on
        craw = GnuBgAnalyzer._match_prefix(1, 3, True)
        self.assertEqual(craw, "new match 3\nset score 0 2\n")
        self.assertNotIn("postcrawford", craw)

        # Post-Crawford: 1-away vs 3-away and 3-away vs 1-away -> set postcrawford on
        self.assertEqual(
            GnuBgAnalyzer._match_prefix(1, 3, False),
            "new match 3\nset score 0 2\nset postcrawford on\n",
        )
        self.assertEqual(
            GnuBgAnalyzer._match_prefix(3, 1, False),
            "new match 3\nset score 2 0\nset postcrawford on\n",
        )

        # DMP: 1-away vs 1-away
        self.assertIn("new match 1\nset score 0 0\n", GnuBgAnalyzer._match_prefix(1, 1, False))

    def test_preroll_command_fields(self):
        analyzer = GnuBgAnalyzer(eval_level="2ply")
        cmd = analyzer._build_preroll_command(
            _RACE_BOARD, cube_value=2, cube_owner="opponent",
            away1=2, away2=5, is_crawford=False, jacoby=False,
        )
        self.assertIn("new match 5\n", cmd)
        self.assertIn("set score 0 3\n", cmd)
        self.assertIn("set jacoby off\n", cmd)
        self.assertIn("set evaluation chequer eval plies 1\n", cmd)
        self.assertIn("set evaluation cubedecision eval plies 1\n", cmd)
        self.assertIn("set cube value 2\n", cmd)
        self.assertIn("set cube owner 0\n", cmd)
        self.assertIn(f"set board simple {_board_simple_str(_RACE_BOARD)}\n", cmd)
        self.assertTrue(cmd.endswith("set turn 1\neval\n"))
        self.assertNotIn("\nhint\n", cmd)

    def test_preroll_command_centered_and_player_cube(self):
        analyzer = GnuBgAnalyzer(eval_level="1ply")
        cmd_c = analyzer._build_preroll_command(_RACE_BOARD, cube_value=1, cube_owner="centered")
        self.assertIn("set cube centre\n", cmd_c)
        self.assertIn("set jacoby on\n", cmd_c)

        cmd_p = analyzer._build_preroll_command(_RACE_BOARD, cube_value=4, cube_owner="player", jacoby=False)
        self.assertIn("set cube value 4\n", cmd_p)
        self.assertIn("set cube owner 1\n", cmd_p)
        self.assertIn("set jacoby off\n", cmd_p)

        with self.assertRaises(ValueError):
            analyzer._build_preroll_command(_RACE_BOARD, cube_owner="bogus")

    def test_batch_postmove_flips_board_owner_and_scores(self):
        analyzer = GnuBgAnalyzer(eval_level="1ply")
        # Mover is 2-away vs opp 5-away, mover owns 2-cube ("player").
        # After mover's turn, opponent is on roll:
        #   - opponent is 5-away vs mover 2-away -> set score 3 0
        #   - cube belongs to mover (opponent's opponent = player 0) -> set cube owner 0
        #   - board is flipped to opponent's POV
        cmd = analyzer._build_batch_postmove_command(
            [_RACE_BOARD, _BLITZ_BOARD],
            cube_value=2, cube_owner="player",
            away1=2, away2=5, is_crawford=False, jacoby=False,
        )
        self.assertIn("new match 5\nset score 3 0\n", cmd)
        self.assertIn("set cube value 2\nset cube owner 0\n", cmd)
        self.assertIn(f"set board simple {_board_simple_str(_flip_board(_RACE_BOARD))}\n", cmd)
        self.assertIn(f"set board simple {_board_simple_str(_flip_board(_BLITZ_BOARD))}\n", cmd)
        self.assertEqual(cmd.count("\neval\n"), 2)
        self.assertNotIn("\nhint\n", cmd)

        # Reverse: mover faces opponent-owned cube at 5-away vs 2-away ->
        # opponent on roll is 2-away vs 5-away (set score 0 3) and owns cube (set cube owner 1).
        cmd_opp = analyzer._build_batch_postmove_command(
            [_RACE_BOARD],
            cube_value=2, cube_owner="opponent",
            away1=5, away2=2, is_crawford=False, jacoby=False,
        )
        self.assertIn("new match 5\nset score 0 3\n", cmd_opp)
        self.assertIn("set cube value 2\nset cube owner 1\n", cmd_opp)

    def test_post_move_analytics_emits_exact_flipped_preroll_command(self):
        """post_move_analytics(board, owner, a1, a2) must send the exact same
        GNUbg command as cube_action(flip(board), flip(owner), a2, a1)."""
        from unittest.mock import patch
        import neongammon.gnubg as gnubg_mod

        analyzer = GnuBgAnalyzer(eval_level="1ply")
        captured = []

        def fake_run(cmd, timeout=60, gnubg_path=None):
            captured.append(cmd)
            return _EVAL_MATCH_CRAWFORD_1A3A

        with patch.object(gnubg_mod, "_run_gnubg", side_effect=fake_run):
            for owner in ("centered", "player", "opponent"):
                for a1, a2, craw in [(0, 0, False), (2, 5, False), (1, 3, True), (1, 3, False)]:
                    if craw and owner != "centered":
                        continue
                    cv = 1 if craw else 2
                    captured.clear()
                    analyzer.post_move_analytics(
                        _RACE_BOARD, cube_owner=owner, cube_value=cv,
                        away1=a1, away2=a2, is_crawford=craw,
                    )
                    analyzer.cube_action(
                        _flip_board(_RACE_BOARD),
                        cube_owner=_flip_cube_owner(owner), cube_value=cv,
                        away1=a2, away2=a1, is_crawford=craw,
                    )
                    self.assertEqual(
                        captured[0], captured[1],
                        f"Command mismatch for owner={owner}, away=({a1},{a2}), craw={craw}",
                    )

    def test_checker_play_raises_on_truncated_eval_output(self):
        """checker_play must raise instead of silently dropping moves when
        GNUbg output contains fewer eval sections than candidates."""
        from unittest.mock import patch
        import neongammon.gnubg as gnubg_mod

        analyzer = GnuBgAnalyzer(eval_level="1ply")
        with patch.object(gnubg_mod, "_run_gnubg", return_value=_EVAL_MONEY_OPP_1PLY):
            with self.assertRaises(ValueError):
                analyzer.checker_play(_STARTING_BOARD, 3, 1, cube_value=2, cube_owner="opponent")

    def test_invalid_eval_level_rejected_before_subprocess(self):
        """Reject unsupported eval_level strings, non-strings, and injection attempts."""
        bad_levels = [True, False, 0, 1, "0ply", "5ply", "1ply\n!sh", None]
        for bad in bad_levels:
            with self.subTest(eval_level=bad):
                with self.assertRaises(ValueError):
                    GnuBgAnalyzer(eval_level=bad)


class TestGnubgParsers(unittest.TestCase):
    """Binary-free parser unit tests on real captured GNUbg eval/hint outputs."""

    def test_parse_eval_money_centered_with_cube_analysis(self):
        r = _parse_eval_single(_EVAL_MONEY_CENTERED_0PLY, n_plies=0)
        self.assertAlmostEqual(r["p_win"], 0.253, places=4)
        self.assertAlmostEqual(r["equity_cubeless"], -0.494, places=4)
        self.assertAlmostEqual(r["equity_nd"], -0.757, places=4)
        self.assertAlmostEqual(r["equity_dt"], -1.585, places=4)
        self.assertAlmostEqual(r["equity_dp"], 1.000, places=4)
        self.assertTrue(r["can_double"])
        self.assertAlmostEqual(r["optimal_equity"], -0.757, places=4)
        self.assertIn("No double", r["optimal_action"])

    def test_parse_eval_money_opponent_cube_1ply_no_cube_analysis(self):
        r0 = _parse_eval_single(_EVAL_MONEY_OPP_1PLY, n_plies=0)
        self.assertAlmostEqual(r0["p_win"], 0.253, places=4)
        self.assertAlmostEqual(r0["equity_cubeless"], -0.494, places=4)
        self.assertAlmostEqual(r0["equity_nd"], -0.793, places=4)
        self.assertFalse(r0["can_double"])
        self.assertIsNone(r0["equity_dt"])
        self.assertAlmostEqual(r0["optimal_equity"], -0.793, places=4)

        r1 = _parse_eval_single(_EVAL_MONEY_OPP_1PLY, n_plies=1)
        self.assertAlmostEqual(r1["p_win"], 0.255, places=4)
        self.assertAlmostEqual(r1["equity_cubeless"], -0.491, places=4)
        self.assertAlmostEqual(r1["equity_nd"], -0.816, places=4)
        self.assertFalse(r1["can_double"])
        self.assertAlmostEqual(r1["optimal_equity"], -0.816, places=4)

    def test_parse_eval_match_blitz_too_good(self):
        r = _parse_eval_single(_EVAL_MATCH_2A5A_BLITZ_0PLY, n_plies=0)
        self.assertAlmostEqual(r["p_win"], 0.944, places=4)
        self.assertAlmostEqual(r["p_gw"], 0.486, places=4)
        self.assertAlmostEqual(r["p_bw"], 0.011, places=4)
        self.assertAlmostEqual(r["equity_cubeless"], 1.777, places=4)
        self.assertAlmostEqual(r["equity_nd"], 1.731, places=4)
        self.assertAlmostEqual(r["equity_dt"], 2.436, places=4)
        self.assertAlmostEqual(r["equity_dp"], 1.000, places=4)
        self.assertTrue(r["can_double"])
        # Too good to double: optimal is ND (+1.731), NOT DP (+1.000)
        self.assertAlmostEqual(r["optimal_equity"], 1.731, places=4)

    def test_parse_eval_match_redouble_take_1ply(self):
        r = _parse_eval_single(_EVAL_MATCH_5A2A_PLAYER_REDOUBLE_1PLY, n_plies=1)
        self.assertAlmostEqual(r["p_win"], 0.254, places=4)
        self.assertAlmostEqual(r["equity_cubeless"], -0.492, places=4)
        self.assertAlmostEqual(r["equity_nd"], -0.223, places=4)
        self.assertAlmostEqual(r["equity_dt"], -0.140, places=4)
        self.assertAlmostEqual(r["equity_dp"], 1.000, places=4)
        self.assertTrue(r["can_double"])
        # Redouble/take is better than ND -> optimal_equity is DT (-0.140)
        self.assertAlmostEqual(r["optimal_equity"], -0.140, places=4)

    def test_parse_eval_match_crawford_no_cube_analysis(self):
        r = _parse_eval_single(_EVAL_MATCH_CRAWFORD_1A3A, n_plies=0)
        self.assertAlmostEqual(r["p_win"], 0.944, places=4)
        self.assertAlmostEqual(r["equity_cubeless"], 0.889, places=4)
        self.assertAlmostEqual(r["equity_nd"], 0.889, places=4)
        self.assertAlmostEqual(r["optimal_equity"], 0.889, places=4)
        self.assertFalse(r["can_double"])

    def test_parse_eval_bearoff2_double_pass(self):
        r = _parse_eval_single(_EVAL_BEAROFF2_2PLY, n_plies=2)
        self.assertAlmostEqual(r["p_win"], 0.794, places=4)
        self.assertAlmostEqual(r["equity_cubeless"], 0.589, places=4)
        self.assertAlmostEqual(r["equity_nd"], 0.769, places=4)
        self.assertAlmostEqual(r["equity_dt"], 1.162, places=4)
        self.assertAlmostEqual(r["equity_dp"], 1.000, places=4)
        self.assertAlmostEqual(r["optimal_equity"], 1.000, places=4)

    def test_parse_eval_batch_ignores_ascii_board_headers(self):
        results = _parse_eval_batch(_EVAL_BATCH_TWO_BOARDS, n_plies=0)
        self.assertEqual(len(results), 2)
        self.assertAlmostEqual(results[0]["p_win"], 0.253, places=4)
        self.assertAlmostEqual(results[0]["equity_nd"], -0.494, places=4)
        self.assertAlmostEqual(results[1]["p_win"], 0.521, places=4)
        self.assertAlmostEqual(results[1]["p_gw"], 0.154, places=4)
        self.assertAlmostEqual(results[1]["p_gl"], 0.130, places=4)
        self.assertAlmostEqual(results[1]["equity_nd"], 0.268, places=4)

    def test_parse_eval_errors_on_empty_or_malformed(self):
        with self.assertRaises(ValueError):
            _parse_eval_single("no evaluation here", n_plies=0)
        with self.assertRaises(ValueError):
            _parse_eval_section("Evaluator:\tRace\n(no rows)", n_plies=0)

    def test_parse_cube_parsers_raise_value_error_on_truncated_output(self):
        """Issue #175: truncated cube sections raise ValueError instead of IndexError."""
        malformed_outputs = [
            "Cube analysis",
            "Cube analysis\n0-ply cubeless equity +0.100",
            "Cube analysis\n   \n  0.500 0.100 0.000 - 0.500 0.100 0.000",
            "Cube analysis\n0-ply cubeless equity +0.100\n  0.500 0.100 0.000",
        ]
        for text in malformed_outputs:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    _parse_cube_section_full(text.split("\n"))

    def test_cube_action_no_double_returns_clean_result(self):
        """Mocked cube_action when opponent owns cube returns should_double=False
        without crashing."""
        from unittest.mock import patch
        import neongammon.gnubg as gnubg_mod

        analyzer = GnuBgAnalyzer(eval_level="2ply")
        with patch.object(gnubg_mod, "_run_gnubg", return_value=_EVAL_MONEY_OPP_1PLY):
            res = analyzer.cube_action(_RACE_BOARD, cube_value=4, cube_owner="opponent")
        self.assertFalse(res.should_double)
        self.assertEqual(res.optimal_action, "No Double")
        self.assertAlmostEqual(res.equity_nd, -0.816, places=4)
        self.assertAlmostEqual(res.optimal_equity, -0.816, places=4)
        self.assertAlmostEqual(res.cubeless_equity, -0.491, places=4)
        self.assertAlmostEqual(res.probs.win, 0.255, places=4)


@pytest.mark.gnubg
@unittest.skipUnless(_GNUBG_FOUND, _NO_GNUBG)
class TestGnuBgAnalyzerLive(unittest.TestCase):
    """Live GNUbg integration tests covering score/owner symmetry, opponent
    cube ownership, Crawford/post-Crawford/DMP, and BgBotAnalyzer agreement."""

    def test_post_move_analytics_score_and_owner_symmetry(self):
        """post_move_analytics(board, owner, a1, a2) must match the negated
        pre-roll cube_action of (flip(board), flip(owner), a2, a1)."""
        analyzer = GnuBgAnalyzer(eval_level="1ply")
        cases = [
            # (board, cube_owner, cube_value, away1, away2, is_crawford)
            (_RACE_BOARD, "player", 2, 2, 5, False),
            (_RACE_BOARD, "opponent", 2, 2, 5, False),
            (_RACE_BOARD, "player", 2, 5, 2, False),
            (_RACE_BOARD, "opponent", 2, 5, 2, False),
            (_flip_board(_RACE_BOARD), "centered", 1, 2, 5, False),
            (_flip_board(_RACE_BOARD), "centered", 1, 5, 2, False),
            (_BLITZ_BOARD, "centered", 1, 2, 5, False),
            (_BLITZ_BOARD, "player", 2, 2, 5, False),
            (_BLITZ_BOARD, "opponent", 2, 2, 5, False),
            (_BLITZ_BOARD, "centered", 1, 1, 3, True),
            (_BLITZ_BOARD, "centered", 1, 3, 1, True),
            (_BLITZ_BOARD, "centered", 1, 1, 3, False),
            (_BLITZ_BOARD, "centered", 1, 3, 1, False),
            (_BLITZ_BOARD, "centered", 1, 1, 1, False),
            (_RACE_BOARD, "player", 2, 0, 0, False),
            (_RACE_BOARD, "opponent", 2, 0, 0, False),
        ]
        for board, owner, cv, a1, a2, craw in cases:
            with self.subTest(owner=owner, cv=cv, away=(a1, a2), craw=craw):
                pm = analyzer.post_move_analytics(
                    board, cube_owner=owner, cube_value=cv,
                    away1=a1, away2=a2, is_crawford=craw,
                )
                opp_ca = analyzer.cube_action(
                    _flip_board(board),
                    cube_value=cv,
                    cube_owner=_flip_cube_owner(owner),
                    away1=a2, away2=a1, is_crawford=craw,
                )
                self.assertAlmostEqual(pm.probs.win, 1.0 - opp_ca.probs.win, places=3)
                self.assertAlmostEqual(pm.probs.gammon_win, opp_ca.probs.gammon_loss, places=3)
                self.assertAlmostEqual(pm.probs.backgammon_win, opp_ca.probs.backgammon_loss, places=3)
                self.assertAlmostEqual(pm.probs.gammon_loss, opp_ca.probs.gammon_win, places=3)
                self.assertAlmostEqual(pm.probs.backgammon_loss, opp_ca.probs.backgammon_win, places=3)
                self.assertAlmostEqual(pm.cubeless_equity, -opp_ca.cubeless_equity, places=3)
                self.assertAlmostEqual(pm.cubeful_equity, -opp_ca.equity_nd, places=3)

        # Explicitly verify asymmetric match scores are NOT swapped:
        # On flip(_RACE_BOARD) (mover leads strongly), centered 1-cube:
        # at 2-away vs 5-away, opponent trails 5a-2a and has big cube leverage
        # -> mover's ND cubeful equity (+0.846) is substantially higher than
        # at 5-away vs 2-away (+0.682) — a 0.164 swing!
        pm_2a5a = analyzer.post_move_analytics(
            _flip_board(_RACE_BOARD), cube_owner="centered", cube_value=1,
            away1=2, away2=5,
        )
        pm_5a2a = analyzer.post_move_analytics(
            _flip_board(_RACE_BOARD), cube_owner="centered", cube_value=1,
            away1=5, away2=2,
        )
        self.assertGreater(pm_2a5a.cubeful_equity - pm_5a2a.cubeful_equity, 0.10)

    def test_checker_play_opponent_cube_money_returns_all_16_moves(self):
        analyzer = GnuBgAnalyzer(eval_level="1ply")
        res = analyzer.checker_play(
            _STARTING_BOARD, 3, 1, cube_value=2, cube_owner="opponent",
        )
        self.assertEqual(len(res.moves), 16)
        self.assertAlmostEqual(res.moves[0].equity_diff, 0.0, places=6)
        # Verify sorted descending by cubeful equity
        for i in range(len(res.moves) - 1):
            self.assertGreaterEqual(res.moves[i].equity, res.moves[i + 1].equity)
            self.assertLessEqual(res.moves[i + 1].equity_diff, 0.0)
        # Top move should be 8/5 6/5: positive cubeless (~+0.16), slightly
        # negative cubeful (~-0.01) because opponent owns the 2-cube.
        best = res.moves[0]
        expected_8565 = list(_STARTING_BOARD)
        expected_8565[8] -= 1
        expected_8565[6] -= 1
        expected_8565[5] += 2
        self.assertEqual(best.board, expected_8565)
        self.assertGreater(best.cubeless_equity, 0.10)
        self.assertLess(best.equity, 0.05)
        self.assertGreater(best.equity, -0.10)
        for m in res.moves:
            self.assertTrue(0.0 <= m.probs.win <= 1.0)
            self.assertTrue(math.isfinite(m.equity))
            self.assertTrue(math.isfinite(m.cubeless_equity))

    def test_checker_play_asymmetric_match_and_crawford_and_dmp(self):
        analyzer = GnuBgAnalyzer(eval_level="1ply")
        expected_8565 = list(_STARTING_BOARD)
        expected_8565[8] -= 1
        expected_8565[6] -= 1
        expected_8565[5] += 2

        # 2-away vs 5-away, opponent owns 2-cube: opponent redoubles aggressively
        # -> cubeful equity strongly negative (~-0.72).
        res_opp = analyzer.checker_play(
            _STARTING_BOARD, 3, 1, cube_value=2, cube_owner="opponent",
            away1=2, away2=5,
        )
        self.assertEqual(len(res_opp.moves), 16)
        self.assertEqual(res_opp.moves[0].board, expected_8565)
        self.assertLess(res_opp.moves[0].equity, -0.5)

        # 5-away vs 2-away, player owns 2-cube: player has huge match leverage
        # -> cubeful equity strongly positive (~+0.88).
        res_pl = analyzer.checker_play(
            _STARTING_BOARD, 3, 1, cube_value=2, cube_owner="player",
            away1=5, away2=2,
        )
        self.assertEqual(len(res_pl.moves), 16)
        self.assertEqual(res_pl.moves[0].board, expected_8565)
        self.assertGreater(res_pl.moves[0].equity, 0.5)

        # Crawford 1a-3a and DMP 1a-1a both return all 16 moves cleanly
        for a1, a2, craw in [(1, 3, True), (3, 1, True), (1, 1, False)]:
            res = analyzer.checker_play(
                _STARTING_BOARD, 3, 1, cube_value=1, cube_owner="centered",
                away1=a1, away2=a2, is_crawford=craw,
            )
            self.assertEqual(len(res.moves), 16)
            self.assertEqual(res.moves[0].board, expected_8565)

    def test_checker_play_single_candidate_and_forced_pass(self):
        from neongammon.board import possible_moves

        single_cands = possible_moves(_SINGLE_MOVE_BOARD, 1, 6)
        self.assertEqual(len(single_cands), 1)
        self.assertNotEqual(list(single_cands[0]), _SINGLE_MOVE_BOARD)

        # Dancing on a closed board produces a single forced-pass candidate
        # (the unchanged board).
        pass_cands = possible_moves(_FORCED_PASS_BOARD, 1, 6)
        self.assertEqual(len(pass_cands), 1)
        self.assertEqual(list(pass_cands[0]), _FORCED_PASS_BOARD)

        analyzer = GnuBgAnalyzer(eval_level="1ply")
        for owner, a1, a2 in [
            ("opponent", 0, 0),
            ("opponent", 2, 5),
            ("opponent", 5, 2),
            ("player", 2, 5),
            ("centered", 1, 3),
        ]:
            with self.subTest(owner=owner, away=(a1, a2)):
                res = analyzer.checker_play(
                    _SINGLE_MOVE_BOARD, 1, 6,
                    cube_value=2 if owner != "centered" else 1,
                    cube_owner=owner, away1=a1, away2=a2,
                    is_crawford=(a1 == 1 and a2 == 3),
                )
                self.assertEqual(len(res.moves), 1)
                m = res.moves[0]
                self.assertEqual(m.equity_diff, 0.0)
                self.assertTrue(0.0 <= m.probs.win <= 1.0)
                self.assertTrue(math.isfinite(m.equity))
                self.assertTrue(math.isfinite(m.cubeless_equity))
                # Matches negated opponent optimal cube_action on flipped board
                opp_ca = analyzer.cube_action(
                    _flip_board(m.board),
                    cube_value=2 if owner != "centered" else 1,
                    cube_owner=_flip_cube_owner(owner),
                    away1=a2, away2=a1,
                    is_crawford=(a1 == 1 and a2 == 3),
                )
                self.assertAlmostEqual(m.equity, -opp_ca.optimal_equity, places=3)
                self.assertAlmostEqual(m.cubeless_equity, -opp_ca.cubeless_equity, places=3)

        # Forced pass (dance) with opponent-owned cube and asymmetric score
        res_pass = analyzer.checker_play(
            _FORCED_PASS_BOARD, 1, 6, cube_value=2, cube_owner="opponent",
            away1=2, away2=5,
        )
        self.assertEqual(len(res_pass.moves), 1)
        self.assertEqual(res_pass.moves[0].board, _FORCED_PASS_BOARD)
        self.assertTrue(math.isfinite(res_pass.moves[0].equity))

    def test_cube_action_all_cube_owners_money_match_crawford_dmp(self):
        analyzer1 = GnuBgAnalyzer(eval_level="1ply")
        analyzer2 = GnuBgAnalyzer(eval_level="2ply")

        # Money: centered, player, opponent (jacoby True & False)
        for owner, cv, jac in [
            ("centered", 1, True),
            ("centered", 1, False),
            ("player", 2, True),
            ("opponent", 2, True),
            ("opponent", 4, False),
        ]:
            with self.subTest(mode="money", owner=owner, cv=cv, jac=jac):
                res = analyzer1.cube_action(
                    _RACE_BOARD, cube_value=cv, cube_owner=owner, jacoby=jac,
                )
                self.assertTrue(0.0 <= res.probs.win <= 1.0)
                self.assertTrue(math.isfinite(res.equity_nd))
                self.assertTrue(math.isfinite(res.optimal_equity))
                if owner == "opponent":
                    self.assertFalse(res.should_double)
                    self.assertEqual(res.optimal_action, "No Double")
                    self.assertAlmostEqual(res.optimal_equity, res.equity_nd, places=4)

        # Match: asymmetric scores, Crawford, post-Crawford, DMP, dead cube
        match_cases = [
            # (board, owner, cv, a1, a2, craw, must_not_double)
            (_RACE_BOARD, "centered", 1, 2, 5, False, False),
            (_RACE_BOARD, "centered", 1, 5, 2, False, False),
            (_RACE_BOARD, "player", 2, 2, 5, False, True),   # dead cube (2-away on 2-cube)
            (_RACE_BOARD, "player", 2, 5, 2, False, False),  # live redouble
            (_RACE_BOARD, "opponent", 2, 2, 5, False, True),
            (_RACE_BOARD, "opponent", 2, 5, 2, False, True),
            (_BLITZ_BOARD, "centered", 1, 1, 3, True, True),  # Crawford
            (_BLITZ_BOARD, "centered", 1, 3, 1, True, True),  # Crawford
            (_BLITZ_BOARD, "centered", 1, 1, 3, False, True), # post-Crawford leader
            (_BLITZ_BOARD, "centered", 1, 3, 1, False, False),# post-Crawford trailer
            (_BLITZ_BOARD, "centered", 1, 1, 1, False, True), # DMP
        ]
        for board, owner, cv, a1, a2, craw, must_not_double in match_cases:
            with self.subTest(owner=owner, cv=cv, away=(a1, a2), craw=craw):
                res = analyzer1.cube_action(
                    board, cube_value=cv, cube_owner=owner,
                    away1=a1, away2=a2, is_crawford=craw,
                )
                self.assertTrue(0.0 <= res.probs.win <= 1.0)
                self.assertTrue(math.isfinite(res.equity_nd))
                self.assertTrue(math.isfinite(res.equity_dt))
                self.assertTrue(math.isfinite(res.equity_dp))
                self.assertTrue(math.isfinite(res.optimal_equity))
                if must_not_double:
                    self.assertFalse(res.should_double)
                    self.assertEqual(res.optimal_action, "No Double")
                    self.assertAlmostEqual(res.optimal_equity, res.equity_nd, places=4)

        # Verify 2-ply (GNUbg 1-ply) also works with opponent-owned cube
        res2 = analyzer2.cube_action(
            _RACE_BOARD, cube_value=2, cube_owner="opponent", away1=2, away2=5,
        )
        self.assertEqual(res2.eval_level, "2-ply")
        self.assertFalse(res2.should_double)
        self.assertLess(res2.equity_nd, -0.5)

    def test_cross_check_gnubg_vs_bgbot_analyzer(self):
        """Cross-check GnuBgAnalyzer vs BgBotAnalyzer agreement in sign and
        ballpark equity on asymmetric match scores and opponent-owned cubes."""
        from neongammon import BgBotAnalyzer

        gnu = GnuBgAnalyzer(eval_level="1ply")
        bot = BgBotAnalyzer(eval_level="1ply")

        # 1. cube_action comparisons (money opp cube, asymmetric match, Crawford)
        cube_cases = [
            (_RACE_BOARD, 2, "opponent", 0, 0, False),
            (_RACE_BOARD, 2, "player", 0, 0, False),
            (_RACE_BOARD, 2, "opponent", 2, 5, False),
            (_RACE_BOARD, 2, "player", 2, 5, False),
            (_RACE_BOARD, 1, "centered", 2, 5, False),
            (_RACE_BOARD, 1, "centered", 5, 2, False),
            (_BLITZ_BOARD, 1, "centered", 1, 3, True),
            (_BLITZ_BOARD, 2, "opponent", 2, 5, False),
        ]
        for board, cv, owner, a1, a2, craw in cube_cases:
            with self.subTest(check="cube_action", owner=owner, cv=cv, away=(a1, a2), craw=craw):
                g = gnu.cube_action(
                    board, cube_value=cv, cube_owner=owner,
                    away1=a1, away2=a2, is_crawford=craw,
                )
                b = bot.cube_action(
                    board, cube_value=cv, cube_owner=owner,
                    away1=a1, away2=a2, is_crawford=craw,
                )
                # Same sign on ND cubeful equity
                self.assertEqual(math.copysign(1.0, g.equity_nd), math.copysign(1.0, b.equity_nd))
                self.assertLess(
                    abs(g.equity_nd - b.equity_nd), 0.25,
                    f"ND mismatch: gnubg={g.equity_nd:+.4f}, bgbot={b.equity_nd:+.4f}",
                )

        # 2. post_move_analytics comparisons (asymmetric match & owned cubes)
        pm_cases = [
            (_RACE_BOARD, "player", 2, 2, 5),
            (_RACE_BOARD, "opponent", 2, 2, 5),
            (_RACE_BOARD, "player", 2, 5, 2),
            (_flip_board(_RACE_BOARD), "centered", 1, 2, 5),
            (_flip_board(_RACE_BOARD), "centered", 1, 5, 2),
        ]
        for board, owner, cv, a1, a2 in pm_cases:
            with self.subTest(check="post_move", owner=owner, cv=cv, away=(a1, a2)):
                g = gnu.post_move_analytics(
                    board, cube_owner=owner, cube_value=cv, away1=a1, away2=a2,
                )
                b = bot.post_move_analytics(
                    board, cube_owner=owner, cube_value=cv, away1=a1, away2=a2,
                )
                self.assertEqual(
                    math.copysign(1.0, g.cubeful_equity),
                    math.copysign(1.0, b.cubeful_equity),
                )
                self.assertLess(
                    abs(g.cubeful_equity - b.cubeful_equity), 0.25,
                    f"PM cubeful mismatch: gnubg={g.cubeful_equity:+.4f}, bgbot={b.cubeful_equity:+.4f}",
                )

        # 3. checker_play comparisons (STARTING 3-1 with opp cube & match scores)
        bot2 = BgBotAnalyzer(eval_level="2ply")
        cp_cases = [
            (2, "opponent", 0, 0, bot),
            (2, "opponent", 2, 5, bot2),  # 2-ply bot models opp redouble like GNUbg eval
            (2, "player", 5, 2, bot),
        ]
        for cv, owner, a1, a2, ref_bot in cp_cases:
            with self.subTest(check="checker_play", owner=owner, away=(a1, a2)):
                g_cp = gnu.checker_play(
                    _STARTING_BOARD, 3, 1, cube_value=cv, cube_owner=owner,
                    away1=a1, away2=a2,
                )
                b_cp = ref_bot.checker_play(
                    _STARTING_BOARD, 3, 1, cube_value=cv, cube_owner=owner,
                    away1=a1, away2=a2,
                )
                self.assertEqual(len(g_cp.moves), len(b_cp.moves))
                # Same top move (8/5 6/5)
                self.assertEqual(g_cp.moves[0].board, b_cp.moves[0].board)
                self.assertEqual(
                    math.copysign(1.0, g_cp.moves[0].equity),
                    math.copysign(1.0, b_cp.moves[0].equity),
                )
                self.assertLess(
                    abs(g_cp.moves[0].equity - b_cp.moves[0].equity), 0.15,
                    f"Best move eq mismatch: gnubg={g_cp.moves[0].equity:+.4f}, "
                    f"bgbot={b_cp.moves[0].equity:+.4f}",
                )


@pytest.mark.gnubg
@pytest.mark.skipif(not _GNUBG_FOUND, reason=_NO_GNUBG)
def test_policy_answers_do_not_depend_on_earlier_decisions():
    start = [0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5, 5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]
    race = [0, 2, 3, 3, 3, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, -4, -4, -4, 0, 0, 0]
    contact = [0, 0, 0, 0, 1, 3, 2, -2, 2, 2, 0, 0, -3, 3, 0, 0, 0, -4, 0, -5, 2, 0, -1, 0, 0, 0]
    calls = [(contact, 1, "centered", (4, 4), {}), (contact, 1, "centered", (0, 0), {}),
             (start, 2, "player", (3, 1), {}), (start, 1, "centered", (6, 4), {"away1": 1, "away2": 1, "is_crawford": True}),
             (race, 2, "player", (0, 0), {"max_cube_value": 2}), (race, 1, "centered", (0, 0), {}),
             (start, 1, "centered", (3, 1), {"jacoby": False}), (start, 1, "centered", (3, 1), {}),
             (start, 2, "player", (3, 1), {})]

    def answer(policy, board, value, owner, dice, rules):
        output = policy._hint(board, value, owner, dice, **rules)
        return output[output.rindex("board:"):]

    policy = GnuBgPolicy("3ply")
    policy.native_plies = 1  # Results cached at another level would change the 3-ply answers.
    for call in calls[:2]:
        answer(policy, *call)
    policy.native_plies = 2
    shared, processes = [], set()
    for board, value, owner, dice, rules in calls:
        shared.append(answer(policy, board, value, owner, dice, rules))
        processes.add(policy._session.process.pid)
    alone = [answer(GnuBgPolicy("3ply"), *call) for call in calls]
    assert shared == alone
    assert len(processes) == 1

    policy._session.process.kill()
    policy._session.process.wait()
    assert answer(policy, *calls[0]) == alone[0]


@pytest.mark.parametrize("body", ["exit 3", "exec sleep 30"])
def test_policy_reports_a_gnubg_that_does_not_answer(tmp_path, body):
    executable = tmp_path / "gnubg"
    executable.write_text(f"#!/bin/sh\n{body}\n")
    executable.chmod(0o755)
    with pytest.raises(RuntimeError, match="stopped or did not answer"):
        GnuBgPolicy("1ply", executable, timeout=0.5).cube_action([0, 2] + [0] * 22 + [-2, 0])


class TestRunGnubgHomeIsolation(unittest.TestCase):
    def test_run_gnubg_isolates_home_to_temp_directory(self):
        from unittest.mock import Mock, patch
        from neongammon import gnubg

        captured = {}

        def fake_run(argv, **kwargs):
            captured["argv"] = argv
            captured["env"] = kwargs.get("env")
            captured["home_exists"] = os.path.isdir(kwargs["env"]["HOME"])
            captured["cmd_exists"] = os.path.isfile(argv[-1])
            return Mock(returncode=0, stdout="ok", stderr="")

        real_home = os.environ.get("HOME", "")
        with patch("neongammon.gnubg.subprocess.run", side_effect=fake_run):
            out = gnubg._run_gnubg("hint\n", gnubg_path="/usr/bin/true")

        self.assertEqual(out, "ok")
        self.assertTrue(captured["home_exists"])
        self.assertTrue(captured["cmd_exists"])
        self.assertNotEqual(captured["env"]["HOME"], real_home)
        # Temporary directory is cleaned up after _run_gnubg returns.
        self.assertFalse(os.path.exists(captured["env"]["HOME"]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
