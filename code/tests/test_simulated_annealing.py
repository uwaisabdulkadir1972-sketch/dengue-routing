"""Correctness and reproducibility tests for Simulated Annealing."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from test_constructive import construction_instance  # noqa: E402
from dengue_routing.simulated_annealing import (  # noqa: E402
    calibrate_initial_temperature,
    simulated_annealing,
)


class SimulatedAnnealingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instance = construction_instance()
        self.routes = {"K1": ("Y1", "R"), "K2": ("Y2",)}

    def test_temperature_calibration_is_positive(self) -> None:
        calibration = calibrate_initial_temperature(
            self.instance,
            self.routes,
            random.Random(2),
            sample_count=50,
        )
        self.assertGreater(calibration.initial_temperature, 0)

    def test_sa_is_feasible_and_not_worse_than_start(self) -> None:
        result = simulated_annealing(
            self.instance,
            self.routes,
            max_iterations=300,
            seed=4,
            calibration_samples=50,
            reheat_after=100,
            trace_interval=25,
        )
        self.assertTrue(result.evaluation.feasible)
        self.assertLessEqual(
            result.evaluation.total_travel_minutes, result.initial_objective
        )

    def test_seeded_runs_are_reproducible(self) -> None:
        settings = dict(
            max_iterations=200,
            seed=9,
            calibration_samples=30,
            reheat_after=80,
            trace_interval=20,
        )
        first = simulated_annealing(self.instance, self.routes, **settings)
        second = simulated_annealing(self.instance, self.routes, **settings)
        self.assertEqual(first.routes, second.routes)
        self.assertEqual(first.objective_trace, second.objective_trace)


if __name__ == "__main__":
    unittest.main()
