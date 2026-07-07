"""Improving-only local search using the shared neighbourhood operators."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from .evaluator import evaluate_route, evaluate_solution
from .models import ProblemInstance, SolutionEvaluation
from .neighborhoods import changed_travel_delta, random_feasible_neighbor


@dataclass(frozen=True)
class LocalSearchResult:
    routes: dict[str, tuple[str, ...]]
    evaluation: SolutionEvaluation
    iterations: int
    accepted_moves: int
    proposed_by_operator: dict[str, int]
    accepted_by_operator: dict[str, int]
    objective_trace: tuple[tuple[int, float], ...]


DEFAULT_OPERATOR_WEIGHTS = {
    "relocate": 0.32,
    "swap": 0.25,
    "two_opt": 0.20,
    "or_opt": 0.21,
    "priority_escalation": 0.02,
}


def improving_local_search(
    instance: ProblemInstance,
    initial_routes: Mapping[str, Sequence[str]],
    max_iterations: int = 10_000,
    no_improvement_limit: int = 2_000,
    seed: int = 42,
    operator_weights: Mapping[str, float] | None = None,
) -> LocalSearchResult:
    initial_evaluation = evaluate_solution(instance, initial_routes)
    if not initial_evaluation.feasible:
        raise ValueError("Local search requires a feasible initial solution")
    weights = dict(operator_weights or DEFAULT_OPERATOR_WEIGHTS)
    if any(weight < 0 for weight in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("Operator weights must be nonnegative with positive sum")

    rng = random.Random(seed)
    current_routes = {
        team_id: tuple(route) for team_id, route in initial_routes.items()
    }
    current_objective = initial_evaluation.total_travel_minutes
    proposed = {operator: 0 for operator in weights}
    accepted = {operator: 0 for operator in weights}
    trace: list[tuple[int, float]] = [(0, current_objective)]
    accepted_moves = 0
    iterations_without_improvement = 0
    iteration = 0

    operators = list(weights)
    probabilities = [weights[operator] for operator in operators]
    for iteration in range(1, max_iterations + 1):
        operator = rng.choices(operators, weights=probabilities, k=1)[0]
        proposed[operator] += 1
        candidate = random_feasible_neighbor(
            instance, current_routes, rng, operator
        )
        if candidate is None:
            iterations_without_improvement += 1
        else:
            delta = changed_travel_delta(instance, current_routes, candidate)
            if delta < -1e-8:
                current_routes = candidate.routes
                current_objective += delta
                accepted[operator] += 1
                accepted_moves += 1
                iterations_without_improvement = 0
                trace.append((iteration, current_objective))
            else:
                iterations_without_improvement += 1
        if iterations_without_improvement >= no_improvement_limit:
            break

    final_evaluation = evaluate_solution(instance, current_routes)
    if not final_evaluation.feasible:
        raise RuntimeError("Local search produced an infeasible final solution")
    if abs(final_evaluation.total_travel_minutes - current_objective) > 1e-5:
        raise RuntimeError("Incremental objective disagrees with full evaluation")
    return LocalSearchResult(
        routes=current_routes,
        evaluation=final_evaluation,
        iterations=iteration,
        accepted_moves=accepted_moves,
        proposed_by_operator=proposed,
        accepted_by_operator=accepted,
        objective_trace=tuple(trace),
    )
