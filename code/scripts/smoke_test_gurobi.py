"""Solve a tiny hand-checkable MDVRPTW instance; expected optimum is 28."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengue_routing.exact_solver import solve_exact  # noqa: E402
from dengue_routing.models import Node, ProblemInstance, Team  # noqa: E402


def tiny_instance() -> ProblemInstance:
    nodes = (
        Node("D1", "West", "DEPOT", 1.3, 103.7, latest_minutes=100),
        Node("D2", "East", "DEPOT", 1.3, 103.9, latest_minutes=100),
        Node("R", "Red", "CUSTOMER", 1.3, 103.8, 5, 0, 20, "RED", 12),
        Node("Y1", "Yellow 1", "CUSTOMER", 1.3, 103.75, 5, 0, 100, "YELLOW", 3),
        Node("Y2", "Yellow 2", "CUSTOMER", 1.3, 103.85, 5, 0, 100, "YELLOW", 2),
    )
    return ProblemInstance(
        name="tiny_exact_smoke_test",
        nodes=nodes,
        customer_ids=("R", "Y1", "Y2"),
        teams=(Team("K1", "D1"), Team("K2", "D2")),
        travel_minutes=(
            (0, 30, 10, 4, 20),
            (30, 0, 10, 20, 4),
            (10, 10, 0, 6, 6),
            (4, 20, 6, 0, 12),
            (20, 4, 6, 12, 0),
        ),
        shift_minutes=100,
        metadata={},
    )


def main() -> None:
    result = solve_exact(tiny_instance(), time_limit_seconds=10, log_to_console=False)
    if result.status != "OPTIMAL":
        raise AssertionError(f"Expected OPTIMAL, received {result.status}")
    if abs((result.objective or 0.0) - 28.0) > 1e-6:
        raise AssertionError(f"Expected objective 28, received {result.objective}")
    if result.evaluation is None or not result.evaluation.feasible:
        raise AssertionError("Extracted routes failed independent evaluation")
    print(
        f"PASS status={result.status} objective={result.objective} "
        f"routes={result.routes}"
    )


if __name__ == "__main__":
    main()
