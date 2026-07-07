"""Small hand-checkable tests for the shared route evaluator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengue_routing.evaluator import evaluate_route, evaluate_solution  # noqa: E402
from dengue_routing.models import Node, ProblemInstance, Team  # noqa: E402


def tiny_instance(deadline: float = 100.0, shift: float = 100.0) -> ProblemInstance:
    nodes = (
        Node("D", "Depot", "DEPOT", 1.30, 103.80, latest_minutes=shift),
        Node(
            "A", "A", "CUSTOMER", 1.31, 103.81,
            service_minutes=10.0, latest_minutes=deadline, priority="YELLOW",
        ),
        Node(
            "B", "B", "CUSTOMER", 1.32, 103.82,
            service_minutes=10.0, latest_minutes=deadline, priority="YELLOW",
        ),
    )
    return ProblemInstance(
        name="tiny",
        nodes=nodes,
        customer_ids=("A", "B"),
        teams=(Team("K", "D"),),
        travel_minutes=(
            (0.0, 5.0, 20.0),
            (5.0, 0.0, 5.0),
            (20.0, 5.0, 0.0),
        ),
        shift_minutes=shift,
        metadata={},
    )


class RouteEvaluatorTests(unittest.TestCase):
    def test_feasible_route_clock_and_objective(self) -> None:
        route = evaluate_route(tiny_instance(), "K", ["A", "B"])
        self.assertTrue(route.feasible)
        self.assertEqual(route.service_starts, (5.0, 20.0))
        self.assertEqual(route.return_minutes, 50.0)
        self.assertEqual(route.travel_minutes, 30.0)

    def test_deadline_violation_is_detected(self) -> None:
        route = evaluate_route(tiny_instance(deadline=15.0), "K", ["A", "B"])
        self.assertFalse(route.feasible)
        self.assertEqual(route.total_lateness_minutes, 5.0)

    def test_shift_overtime_is_detected(self) -> None:
        route = evaluate_route(tiny_instance(shift=45.0), "K", ["A", "B"])
        self.assertFalse(route.feasible)
        self.assertEqual(route.shift_overtime_minutes, 5.0)

    def test_missing_and_duplicate_customers_are_detected(self) -> None:
        result = evaluate_solution(tiny_instance(), {"K": ["A", "A"]})
        self.assertFalse(result.feasible)
        self.assertTrue(any("Missing customers" in item for item in result.violations))
        self.assertTrue(any("more than once" in item for item in result.violations))

    def test_duplicate_team_ids_are_rejected(self) -> None:
        instance = tiny_instance()
        with self.assertRaisesRegex(ValueError, "Team IDs must be unique"):
            ProblemInstance(
                name="duplicate-teams",
                nodes=instance.nodes,
                customer_ids=instance.customer_ids,
                teams=(Team("K", "D"), Team("K", "D")),
                travel_minutes=instance.travel_minutes,
                shift_minutes=instance.shift_minutes,
                metadata={},
            )

    def test_lookup_properties_return_defensive_copies(self) -> None:
        instance = tiny_instance()
        node_index = instance.node_index
        node_index["A"] = 99
        self.assertEqual(instance.travel("D", "A"), 5.0)


if __name__ == "__main__":
    unittest.main()
