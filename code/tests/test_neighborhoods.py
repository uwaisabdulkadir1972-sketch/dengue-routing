"""Structural and feasibility checks for neighbourhood operators."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from test_constructive import construction_instance  # noqa: E402
from dengue_routing.evaluator import evaluate_solution  # noqa: E402
from dengue_routing.local_search import improving_local_search  # noqa: E402
from dengue_routing.neighborhoods import (  # noqa: E402
    or_opt_move,
    priority_escalation_move,
    random_feasible_neighbor,
    relocate_move,
    swap_move,
    two_opt_move,
)


class NeighborhoodTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instance = construction_instance()
        self.routes = {"K1": ("Y1", "R"), "K2": ("Y2",)}

    def assert_preserves_customers(self, candidate_routes: dict[str, tuple[str, ...]]) -> None:
        before = sorted(stop for route in self.routes.values() for stop in route)
        after = sorted(stop for route in candidate_routes.values() for stop in route)
        self.assertEqual(before, after)

    def test_basic_moves_preserve_customers(self) -> None:
        moves = (
            relocate_move(self.routes, "K1", 0, "K2", 1),
            swap_move(self.routes, "K1", 0, "K2", 0),
            two_opt_move(self.routes, "K1", 0, 1),
            or_opt_move(self.routes, "K1", 0, 2, "K2", 1),
        )
        for move in moves:
            self.assertIsNotNone(move)
            self.assert_preserves_customers(move.routes)

    def test_priority_escalation_starts_red_earlier(self) -> None:
        before = evaluate_solution(self.instance, self.routes)
        red_before = next(
            schedule.service_starts[schedule.stops.index("R")]
            for schedule in before.routes
            if "R" in schedule.stops
        )
        move = priority_escalation_move(self.instance, self.routes)
        self.assertIsNotNone(move)
        after = evaluate_solution(self.instance, move.routes)
        red_after = next(
            schedule.service_starts[schedule.stops.index("R")]
            for schedule in after.routes
            if "R" in schedule.stops
        )
        self.assertLess(red_after, red_before)

    def test_random_neighbors_are_feasible(self) -> None:
        rng = random.Random(7)
        for operator in ("relocate", "swap", "two_opt", "or_opt"):
            move = random_feasible_neighbor(
                self.instance, self.routes, rng, operator, max_attempts=100
            )
            if move is not None:
                self.assertTrue(evaluate_solution(self.instance, move.routes).feasible)

    def test_local_search_never_worsens_objective(self) -> None:
        initial = evaluate_solution(self.instance, self.routes)
        result = improving_local_search(
            self.instance,
            self.routes,
            max_iterations=200,
            no_improvement_limit=50,
            seed=3,
        )
        self.assertTrue(result.evaluation.feasible)
        self.assertLessEqual(
            result.evaluation.total_travel_minutes,
            initial.total_travel_minutes,
        )


if __name__ == "__main__":
    unittest.main()
