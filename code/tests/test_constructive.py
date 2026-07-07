"""Tests for both constructive baseline methods."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengue_routing.constructive import (  # noqa: E402
    insertion_travel_delta,
    nearest_depot_greedy,
    priority_first_greedy,
)
from dengue_routing.models import Node, ProblemInstance, Team  # noqa: E402


def construction_instance() -> ProblemInstance:
    nodes = (
        Node("D1", "West", "DEPOT", 1.3, 103.7, latest_minutes=100),
        Node("D2", "East", "DEPOT", 1.3, 103.9, latest_minutes=100),
        Node(
            "R", "Red", "CUSTOMER", 1.3, 103.8,
            service_minutes=5, latest_minutes=20, priority="RED", case_size=12,
        ),
        Node(
            "Y1", "Yellow 1", "CUSTOMER", 1.3, 103.75,
            service_minutes=5, latest_minutes=100, priority="YELLOW", case_size=3,
        ),
        Node(
            "Y2", "Yellow 2", "CUSTOMER", 1.3, 103.85,
            service_minutes=5, latest_minutes=100, priority="YELLOW", case_size=2,
        ),
    )
    travel = (
        (0, 30, 10, 4, 20),
        (30, 0, 10, 20, 4),
        (10, 10, 0, 6, 6),
        (4, 20, 6, 0, 12),
        (20, 4, 6, 12, 0),
    )
    return ProblemInstance(
        name="construction",
        nodes=nodes,
        customer_ids=("R", "Y1", "Y2"),
        teams=(Team("K1", "D1"), Team("K2", "D2")),
        travel_minutes=travel,
        shift_minutes=100,
        metadata={},
    )


class ConstructiveTests(unittest.TestCase):
    def test_insertion_delta_accounts_for_removed_arc(self) -> None:
        instance = construction_instance()
        # D1 -> Y1 -> D1 costs 8. Inserting R gives 4 + 6 + 10 = 20.
        self.assertEqual(
            insertion_travel_delta(instance, "K1", ["Y1"], "R", 1), 12
        )

    def test_nearest_depot_solution_is_complete_and_feasible(self) -> None:
        result = nearest_depot_greedy(construction_instance())
        self.assertTrue(result.evaluation.feasible)
        self.assertEqual(
            sorted(stop for route in result.routes.values() for stop in route),
            ["R", "Y1", "Y2"],
        )

    def test_priority_first_keeps_red_before_yellow(self) -> None:
        result = priority_first_greedy(construction_instance())
        self.assertTrue(result.evaluation.feasible)
        for route in result.routes.values():
            if "R" in route:
                red_position = route.index("R")
                self.assertFalse(any(stop.startswith("Y") for stop in route[:red_position]))


if __name__ == "__main__":
    unittest.main()
