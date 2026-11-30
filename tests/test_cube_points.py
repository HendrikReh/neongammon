# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Tests for cube action points (Take / Double / Cash / Too Good).

Covers the user-supplied match-play reference values:

  - 4-away vs 2-away, centered cv=1, gammonless, live TP = 18.56%
  - 5-away vs 3-away, opp owns cv=2, gammonless, live TP = 15.82%
  - 5-away vs 3-away, opp owns cv=2, gammonless, dead TP = 21.07%
  - 5-away vs 3-away, player owns cv=2, gammonless, dead DP = 38.68%

Plus basic money-game sanity checks.

Run with:
    python -m pytest neongammon/tests/test_cube_points.py -v
"""

import math
import unittest

from neongammon.cube_points import cube_action_points


# Gammonless: only the P(win) matters; all gammon/BG components are zero.
GAMMONLESS = (0.5, 0.0, 0.0, 0.0, 0.0)


class TestMatchPlayReferenceValues(unittest.TestCase):
    """User-supplied reference values verified against the recursive algorithm."""

    def test_test1_centered_cv1_live_tp(self):
        """4-away vs 2-away, centered cv=1, gammonless, live TP = 18.56%."""
        r = cube_action_points(GAMMONLESS, "centered", 1, 4, 2, False, 1.0)
        self.assertAlmostEqual(r.take.live, 0.18564, places=4)

    def test_test2a_opp_owns_cv2_live_tp(self):
        """5-away vs 3-away, opp owns cv=2, gammonless, live TP = 15.82%."""
        r = cube_action_points(GAMMONLESS, "opponent", 2, 5, 3, False, 1.0)
        self.assertAlmostEqual(r.take.live, 0.15821, places=4)

    def test_test2b_opp_owns_cv2_dead_tp(self):
        """5-away vs 3-away, opp owns cv=2, gammonless, dead TP = 21.07%."""
        r = cube_action_points(GAMMONLESS, "opponent", 2, 5, 3, False, 0.0)
        self.assertAlmostEqual(r.take.dead, 0.21073, places=4)

    def test_test3_player_owns_cv2_dead_dp(self):
        """5-away vs 3-away, player owns cv=2, gammonless, dead DP = 38.68%."""
        r = cube_action_points(GAMMONLESS, "player", 2, 5, 3, False, 0.0)
        self.assertAlmostEqual(r.double.dead, 0.38685, places=4)


class TestMatchPlayOwnership(unittest.TestCase):
    def test_player_owns_cannot_take(self):
        r = cube_action_points(GAMMONLESS, "player", 2, 5, 3, False, 0.68)
        self.assertTrue(r.cannot_take)
        self.assertFalse(r.cannot_double)
        self.assertEqual(r.double_label, "Redouble")

    def test_opp_owns_cannot_double(self):
        r = cube_action_points(GAMMONLESS, "opponent", 2, 5, 3, False, 0.68)
        self.assertFalse(r.cannot_take)
        self.assertTrue(r.cannot_double)
        self.assertTrue(r.cannot_cash)
        self.assertTrue(r.cannot_too_good)
        self.assertIsNone(r.double_label)

    def test_centered_all_rows(self):
        r = cube_action_points(GAMMONLESS, "centered", 1, 4, 2, False, 0.68)
        self.assertFalse(r.cannot_take)
        self.assertFalse(r.cannot_double)
        self.assertEqual(r.double_label, "Double")

    def test_crawford_all_na(self):
        r = cube_action_points(GAMMONLESS, "centered", 1, 3, 1, True, 0.68)
        self.assertTrue(r.cannot_take)
        self.assertTrue(r.cannot_double)


class TestMatchPlayCollapses(unittest.TestCase):
    """In the recursive linear-equity model the LIVE thresholds collapse:
    live CP = live TG = live DP = player_cp. The DEAD thresholds are distinct.
    """

    def test_live_collapse_centered(self):
        r = cube_action_points(GAMMONLESS, "centered", 1, 4, 2, False, 1.0)
        # CP == TG == DP at x=1.
        self.assertAlmostEqual(r.cash.live, r.too_good.live, places=5)
        self.assertAlmostEqual(r.cash.live, r.double.live, places=5)

    def test_live_collapse_player_owns(self):
        r = cube_action_points(GAMMONLESS, "player", 2, 5, 3, False, 1.0)
        self.assertAlmostEqual(r.cash.live, r.too_good.live, places=5)
        self.assertAlmostEqual(r.cash.live, r.double.live, places=5)

    def test_dead_distinct_centered(self):
        r = cube_action_points(GAMMONLESS, "centered", 1, 4, 2, False, 0.0)
        # Dead: TG strictly above CP, both above DP.
        self.assertGreater(r.too_good.dead, r.cash.dead)
        self.assertGreater(r.cash.dead, r.double.dead)


class TestMoneyGame(unittest.TestCase):
    """Money-game path (away1=0) should follow the closed-form Janowski
    formulas. Verified against documented gammonless / money values."""

    def test_money_gammonless_centered_x068(self):
        """Money game, centered, no Jacoby, gammonless, x=0.68.

        Closed-form Janowski values (W=L=1):
            TP = 0.5 / 2.34 = 0.21368
            CP = 1.84 / 2.34 = 0.78632
            TG = 2.0 / 2.34 = 0.85470
            ID (no Jacoby) with G(0.68) = 0.68*2.32/(2*1.32) = 0.59758,
                           = (1 + 0.59758) / 2.34 = 0.68273
        """
        r = cube_action_points(
            GAMMONLESS, "centered", 1,
            away1=0, away2=0, is_crawford=False,
            cube_life_index=0.68,
            jacoby=False,  # Turn off Jacoby for the pure ID formula.
        )
        self.assertAlmostEqual(r.take.janowski, 0.21368, places=4)
        self.assertAlmostEqual(r.cash.janowski, 0.78632, places=4)
        self.assertAlmostEqual(r.too_good.janowski, 0.85470, places=4)
        self.assertAlmostEqual(r.double.janowski, 0.68273, places=4)

    def test_money_gammonless_dead(self):
        """At x=0: TP = 0.25, CP = 0.75, TG = 1.0, ID = 0.5."""
        r = cube_action_points(
            GAMMONLESS, "centered", 1,
            away1=0, away2=0,
            cube_life_index=0.0, jacoby=False,
        )
        self.assertAlmostEqual(r.take.janowski, 0.25, places=5)
        self.assertAlmostEqual(r.cash.janowski, 0.75, places=5)
        self.assertAlmostEqual(r.too_good.janowski, 1.0, places=5)
        self.assertAlmostEqual(r.double.janowski, 0.5, places=5)

    def test_money_live_collapses(self):
        """At x=1: ID = CP = TG."""
        r = cube_action_points(
            GAMMONLESS, "centered", 1,
            away1=0, away2=0,
            cube_life_index=1.0, jacoby=False,
        )
        self.assertAlmostEqual(r.double.janowski, r.cash.janowski, places=5)
        self.assertAlmostEqual(r.cash.janowski, r.too_good.janowski, places=5)

    def test_money_jacoby_centered_too_good_impossible(self):
        """Under Jacoby with a centered cube, Too Good is impossible (TG = 1.0).

        Cross-check against bgbot_cpp.cube_decision_1ply(..., jacoby=True) on
        gammon-heavy probabilities: even at very high P(win) and high gammon
        rate, ND equity never exceeds DP (+1.0), so the engine doubles rather
        than playing on as too good.
        """
        from neongammon._native import load_native

        bgbot_cpp = load_native()
        # Gammon-heavy position (W = 1.67, L = 1.25).
        probs = (0.90, 0.55, 0.05, 0.02, 0.005)
        for x in (0.0, 0.68, 1.0):
            r = cube_action_points(
                probs, "centered", 1,
                away1=0, away2=0,
                cube_life_index=x, jacoby=True,
            )
            self.assertFalse(r.cannot_too_good)
            self.assertEqual(r.too_good.dead, 1.0)
            self.assertEqual(r.too_good.live, 1.0)
            self.assertEqual(r.too_good.janowski, 1.0)

            cd = bgbot_cpp.cube_decision_1ply(
                probs, 1, bgbot_cpp.CubeOwner.CENTERED, x,
                0, 0, False, True,
            )
            self.assertLessEqual(cd.equity_nd, cd.equity_dp + 1e-6)
            if x < 1.0:
                self.assertTrue(cd.should_double)

    def test_money_jacoby_owned_cube_allows_too_good(self):
        """Once the player owns the cube (already turned), Jacoby is inactive
        and Too Good < 1.0 for gammon-heavy positions."""
        from neongammon._native import load_native

        bgbot_cpp = load_native()
        probs = (0.90, 0.55, 0.05, 0.02, 0.005)
        r = cube_action_points(
            probs, "player", 2,
            away1=0, away2=0,
            cube_life_index=0.68, jacoby=True,
        )
        self.assertLess(r.too_good.dead, 1.0)
        self.assertLess(r.too_good.live, 1.0)
        self.assertLess(r.too_good.janowski, 1.0)
        cd = bgbot_cpp.cube_decision_1ply(
            probs, 2, bgbot_cpp.CubeOwner.PLAYER, 0.68,
            0, 0, False, True,
        )
        self.assertGreater(cd.equity_nd, cd.equity_dp)
        self.assertFalse(cd.should_double)

    def test_money_no_jacoby_centered_allows_too_good(self):
        """With jacoby=False and centered cube, gammon-heavy positions have TG < 1.0."""
        probs = (0.90, 0.55, 0.05, 0.02, 0.005)
        r = cube_action_points(
            probs, "centered", 1,
            away1=0, away2=0,
            cube_life_index=0.68, jacoby=False,
        )
        self.assertLess(r.too_good.dead, 1.0)
        self.assertLess(r.too_good.live, 1.0)
        self.assertLess(r.too_good.janowski, 1.0)


class TestPostCrawford(unittest.TestCase):
    """Spot-check post-Crawford scores route through the MET correctly."""

    def test_dead_cube_take_and_cash_points(self):
        # The post-Crawford leader needs only a 2.394% chance to take.
        # The same threshold is a 97.606% cash point for the trailer.
        leader = cube_action_points(GAMMONLESS, "centered", 1, 1, 3)
        trailer = cube_action_points(GAMMONLESS, "centered", 1, 3, 1)
        self.assertAlmostEqual(leader.take.dead, 0.02394, places=6)
        self.assertAlmostEqual(trailer.cash.dead, 0.97606, places=6)

    def test_post_crawford_does_not_crash(self):
        """Post-Crawford leader (player 1-away, is_crawford=False) with centered cube:
        leader cannot double, cash, or be too good, but can still take."""
        r = cube_action_points(GAMMONLESS, "centered", 1, 1, 4, False, 0.68)
        self.assertTrue(r.cannot_double)
        self.assertTrue(r.cannot_cash)
        self.assertTrue(r.cannot_too_good)
        self.assertIsNone(r.double_label)
        self.assertTrue(math.isnan(r.double.janowski))
        self.assertFalse(r.cannot_take)
        self.assertFalse(math.isnan(r.take.dead))

    def test_post_crawford_trailer_cannot_take(self):
        """Post-Crawford trailer (4-away vs 1-away, centered) can double but cannot take."""
        r = cube_action_points(GAMMONLESS, "centered", 1, 4, 1, False, 0.68)
        self.assertFalse(r.cannot_double)
        self.assertEqual(r.double_label, "Double")
        self.assertTrue(r.cannot_take)
        self.assertTrue(math.isnan(r.take.dead))
        self.assertTrue(math.isnan(r.take.live))
        self.assertTrue(math.isnan(r.take.janowski))

    def test_dmp_and_dead_cubes_mark_all_actions_ineligible(self):
        """DMP (1a-1a) and dead cubes (cv >= away) must flag every row as N/A."""
        for owner, cv, a1, a2 in (
            ("centered", 1, 1, 1),   # DMP
            ("centered", 2, 2, 2),   # dead centered cube
            ("player", 2, 2, 3),     # player owns dead cube
            ("opponent", 2, 3, 2),   # opponent owns dead cube
        ):
            r = cube_action_points(GAMMONLESS, owner, cv, a1, a2, False, 0.68)
            self.assertTrue(r.cannot_double, (owner, cv, a1, a2))
            self.assertTrue(r.cannot_take, (owner, cv, a1, a2))
            self.assertTrue(r.cannot_cash, (owner, cv, a1, a2))
            self.assertTrue(r.cannot_too_good, (owner, cv, a1, a2))
            self.assertIsNone(r.double_label, (owner, cv, a1, a2))
            for triple in (r.take, r.double, r.cash, r.too_good):
                self.assertTrue(math.isnan(triple.dead))
                self.assertTrue(math.isnan(triple.live))
                self.assertTrue(math.isnan(triple.janowski))

    def test_invalid_away_scores_and_cube_value_raise(self):
        for a1, a2 in ((0, 5), (5, 0), (-1, 5), (-1, -2)):
            with self.assertRaises(ValueError):
                cube_action_points(GAMMONLESS, "centered", 1, a1, a2)
        for bad_cv in (0, -1, 3):
            with self.assertRaises(ValueError):
                cube_action_points(GAMMONLESS, "centered", bad_cv, 0, 0)


class TestNoGammonsToggle(unittest.TestCase):
    """Regression: ``no_gammons=True`` used to forget to zero out the
    cumulative gammon field (probs[1] was being set to P(win) instead of 0),
    which displayed W=L=2 for match play because every win counted as a
    gammon."""

    def test_no_gammons_wl_is_1_match_play(self):
        """Real probs with gammons → no_gammons=True should give W=L=1."""
        probs_with_gammons = (0.55, 0.20, 0.03, 0.12, 0.02)
        r = cube_action_points(
            probs_with_gammons, "centered", 1,
            away1=5, away2=3, is_crawford=False,
            cube_life_index=0.68, no_gammons=True,
        )
        self.assertAlmostEqual(r.W, 1.0, places=5)
        self.assertAlmostEqual(r.L, 1.0, places=5)

    def test_no_gammons_wl_is_1_money(self):
        """Same check for money game."""
        probs_with_gammons = (0.55, 0.20, 0.03, 0.12, 0.02)
        r = cube_action_points(
            probs_with_gammons, "centered", 1,
            cube_life_index=0.68, no_gammons=True,
        )
        self.assertAlmostEqual(r.W, 1.0, places=5)
        self.assertAlmostEqual(r.L, 1.0, places=5)

    def test_no_gammons_reproduces_user_test_values(self):
        """With real-probs input + no_gammons=True, match-play points should
        match the gammonless reference values we use elsewhere."""
        probs_with_gammons = (0.5, 0.10, 0.01, 0.10, 0.01)
        r = cube_action_points(
            probs_with_gammons, "centered", 1,
            away1=4, away2=2, is_crawford=False,
            cube_life_index=1.0, no_gammons=True,
        )
        self.assertAlmostEqual(r.take.live, 0.18564, places=4)


class TestJanowskiExactAtIntermediateX(unittest.TestCase):
    """The Janowski ("Estimate") column at intermediate x comes from binary
    searching ``cube_decision_1ply`` at that x — i.e. the exact Janowski
    interpolation of the piecewise-linear ``cl2cf_match`` equity curves.

    These are the match-play analogues of the money-game closed-form
    formulas like ``TP(x) = (L-0.5)/(W+L+0.5x)``. We verify that:

    1. The Janowski value at x=0 equals the dead-cube column.
    2. The Janowski value at x=1 equals the live-cube column.
    3. At intermediate x (0.68) the values match an independent empirical
       probe of ``cube_decision_1ply`` — i.e. they are _not_ a linear
       interpolation of dead and live.
    """

    def test_janowski_x0_matches_dead(self):
        r = cube_action_points(GAMMONLESS, "centered", 1, 4, 2, False, 0.0)
        self.assertAlmostEqual(r.take.janowski, r.take.dead, places=4)
        self.assertAlmostEqual(r.cash.janowski, r.cash.dead, places=4)

    def test_janowski_x1_matches_live(self):
        r = cube_action_points(GAMMONLESS, "centered", 1, 4, 2, False, 1.0)
        self.assertAlmostEqual(r.take.janowski, r.take.live, places=4)
        self.assertAlmostEqual(r.cash.janowski, r.cash.live, places=4)

    def test_janowski_x068_exact_dp_test3(self):
        """5-away vs 3-away, player owns cv=2, gammonless, x=0.68.

        Independent derivation: at x=0.68 the double point solves
        ``equity_nd(p, 0.68) = equity_dt(p, 0.68)`` in the
        cl2cf_match_owned piecewise linear (cv=2 player-owns, cv=4 opp-owns
        dead), which gives p ≈ 54.106%.

        Linear interpolation of the dead endpoint (38.68%) and live endpoint
        (66.60%) gives 57.67% — we explicitly check we're _not_ doing that.
        """
        r = cube_action_points(GAMMONLESS, "player", 2, 5, 3, False, 0.68)
        self.assertAlmostEqual(r.double.janowski, 0.54106, places=3)
        # Sanity: significantly different from a linear interp of endpoints.
        linear_interp = 0.32 * r.double.dead + 0.68 * r.double.live
        self.assertGreater(abs(r.double.janowski - linear_interp), 0.02)

    def test_janowski_x068_exact_tp_test1(self):
        """Test 1 centered cv=1 at x=0.68: TP ≈ 22.10%."""
        r = cube_action_points(GAMMONLESS, "centered", 1, 4, 2, False, 0.68)
        self.assertAlmostEqual(r.take.janowski, 0.22100, places=3)

    def test_janowski_x068_exact_tp_test2(self):
        """Test 2 opp-owns cv=2 at x=0.68: TP ≈ 17.19%."""
        r = cube_action_points(GAMMONLESS, "opponent", 2, 5, 3, False, 0.68)
        self.assertAlmostEqual(r.take.janowski, 0.17192, places=3)


if __name__ == "__main__":
    unittest.main()
