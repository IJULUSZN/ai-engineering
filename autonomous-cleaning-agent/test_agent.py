"""Unit tests for the Autonomous Cleaning Agent."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))

from agent import (
    robot_brain,
    robust_robot_brain,
    run_battery_simulation,
    run_noisy_simulation,
    run_reflex_simulation,
    run_sensor_diagnostics,
)


class TestAutonomousCleaningAgent(unittest.TestCase):
    def test_reflex_brain(self) -> None:
        self.assertEqual(robot_brain(1), "CLEAN")
        self.assertEqual(robot_brain(0), "MOVE_RIGHT")

    def test_robust_brain_handles_unknown(self) -> None:
        self.assertEqual(robust_robot_brain(1), "CLEAN")
        self.assertEqual(robust_robot_brain(0), "MOVE_RIGHT")
        self.assertEqual(robust_robot_brain("UNKNOWN"), "RESCAN")

    def test_reflex_simulation_cleans_all(self) -> None:
        res = run_reflex_simulation([1, 0, 1, 1, 0])
        self.assertTrue(res.cleaned_all)
        self.assertEqual(res.final_hallway, [0, 0, 0, 0, 0])
        self.assertEqual(res.steps, 8)

    def test_battery_simulation_stops_when_depleted(self) -> None:
        res = run_battery_simulation([1, 1, 1, 1, 1], initial_battery=4, clean_cost=2, move_cost=1)
        self.assertFalse(res.cleaned_all)
        self.assertEqual(res.final_hallway, [0, 1, 1, 1, 1])
        self.assertEqual(res.remaining_battery, 1)

    def test_noisy_simulation_cleans_all_with_rescans(self) -> None:
        res = run_noisy_simulation([1, 0, 1, 1, 0], failure_rate=0.20, seed=42)
        self.assertTrue(res.cleaned_all)
        self.assertEqual(res.final_hallway, [0, 0, 0, 0, 0])
        self.assertGreaterEqual(res.rescans, 0)

    def test_sensor_diagnostics_empirical_rate(self) -> None:
        diag = run_sensor_diagnostics(trials=10000, failure_rate=0.20, seed=42)
        self.assertTrue(18.0 <= diag["error_rate_pct"] <= 22.0)


if __name__ == "__main__":
    unittest.main()
