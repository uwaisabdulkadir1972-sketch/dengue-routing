"""Simulated Annealing using the shared feasible neighbourhood engine."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from .evaluator import evaluate_solution
from .local_search import DEFAULT_OPERATOR_WEIGHTS, improving_local_search
from .models import ProblemInstance, SolutionEvaluation
from .neighborhoods import changed_travel_delta, random_feasible_neighbor


@dataclass(frozen=True)
class TemperatureCalibration:
    initial_temperature: float
    positive_delta_mean: float
    positive_delta_count: int
    target_acceptance_probability: float


@dataclass(frozen=True)
class SimulatedAnnealingResult:
    routes: dict[str, tuple[str, ...]]
    evaluation: SolutionEvaluation
    initial_objective: float
    final_current_objective: float
    annealing_best_objective: float
    iterations: int
    initial_temperature: float
    final_temperature: float
    cooling_rate: float
    reheats: int
    accepted_moves: int
    accepted_worsening_moves: int
    proposed_by_operator: dict[str, int]
    feasible_by_operator: dict[str, int]
    accepted_by_operator: dict[str, int]
    objective_trace: tuple[tuple[int, float, float, float], ...]
    calibration: TemperatureCalibration
    seed: int
    polishing_iterations: int
    polishing_accepted_moves: int


def calibrate_initial_temperature(
    instance: ProblemInstance,
    routes: Mapping[str, Sequence[str]],
    rng: random.Random,
    sample_count: int = 200,
    target_acceptance_probability: float = 0.80,
    operator_weights: Mapping[str, float] | None = None,
) -> TemperatureCalibration:
    """Choose T0 so an average uphill move is accepted at the target rate."""

    if not 0.0 < target_acceptance_probability < 1.0:
        raise ValueError("Target acceptance probability must be between 0 and 1")
    weights = dict(operator_weights or DEFAULT_OPERATOR_WEIGHTS)
    operators = list(weights)
    probabilities = [weights[operator] for operator in operators]
    probe_routes = {team_id: tuple(route) for team_id, route in routes.items()}
    positive_deltas: list[float] = []

    for _ in range(sample_count):
        operator = rng.choices(operators, weights=probabilities, k=1)[0]
        candidate = random_feasible_neighbor(
            instance, probe_routes, rng, operator, max_attempts=20
        )
        if candidate is None:
            continue
        delta = changed_travel_delta(instance, probe_routes, candidate)
        if delta > 1e-8:
            positive_deltas.append(delta)
        # A feasible random walk samples more varied route structures than
        # repeatedly perturbing only the initial solution.
        probe_routes = candidate.routes

    if positive_deltas:
        mean_delta = sum(positive_deltas) / len(positive_deltas)
        initial_temperature = -mean_delta / math.log(target_acceptance_probability)
    else:
        initial_objective = evaluate_solution(instance, routes).total_travel_minutes
        mean_delta = 0.0
        initial_temperature = max(1.0, 0.05 * initial_objective)
    return TemperatureCalibration(
        initial_temperature=initial_temperature,
        positive_delta_mean=mean_delta,
        positive_delta_count=len(positive_deltas),
        target_acceptance_probability=target_acceptance_probability,
    )


def simulated_annealing(
    instance: ProblemInstance,
    initial_routes: Mapping[str, Sequence[str]],
    max_iterations: int = 20_000,
    seed: int = 42,
    initial_acceptance_probability: float = 0.80,
    final_temperature_ratio: float = 0.01,
    calibration_samples: int = 200,
    reheat_after: int = 3_000,
    reheat_ratio: float = 0.20,
    max_reheats: int = 2,
    trace_interval: int = 100,
    operator_weights: Mapping[str, float] | None = None,
    polish_iterations: int = 0,
) -> SimulatedAnnealingResult:
    initial_evaluation = evaluate_solution(instance, initial_routes)
    if not initial_evaluation.feasible:
        raise ValueError("Simulated Annealing requires a feasible initial solution")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not 0.0 < final_temperature_ratio < 1.0:
        raise ValueError("final_temperature_ratio must be between 0 and 1")

    weights = dict(operator_weights or DEFAULT_OPERATOR_WEIGHTS)
    if any(weight < 0 for weight in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("Operator weights must be nonnegative with positive sum")
    operators = list(weights)
    probabilities = [weights[operator] for operator in operators]
    rng = random.Random(seed)
    calibration = calibrate_initial_temperature(
        instance,
        initial_routes,
        rng,
        sample_count=calibration_samples,
        target_acceptance_probability=initial_acceptance_probability,
        operator_weights=weights,
    )
    initial_temperature = calibration.initial_temperature
    cooling_rate = final_temperature_ratio ** (1.0 / max_iterations)
    temperature = initial_temperature

    current_routes = {
        team_id: tuple(route) for team_id, route in initial_routes.items()
    }
    best_routes = dict(current_routes)
    current_objective = initial_evaluation.total_travel_minutes
    best_objective = current_objective
    proposed = {operator: 0 for operator in operators}
    feasible = {operator: 0 for operator in operators}
    accepted = {operator: 0 for operator in operators}
    accepted_moves = 0
    accepted_worsening = 0
    reheats = 0
    since_best = 0
    trace: list[tuple[int, float, float, float]] = [
        (0, current_objective, best_objective, temperature)
    ]

    for iteration in range(1, max_iterations + 1):
        operator = rng.choices(operators, weights=probabilities, k=1)[0]
        proposed[operator] += 1
        candidate = random_feasible_neighbor(
            instance, current_routes, rng, operator
        )
        accepted_this_iteration = False
        if candidate is not None:
            feasible[operator] += 1
            delta = changed_travel_delta(instance, current_routes, candidate)
            if delta <= 0.0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
                current_routes = candidate.routes
                current_objective += delta
                accepted[operator] += 1
                accepted_moves += 1
                accepted_this_iteration = True
                if delta > 1e-8:
                    accepted_worsening += 1
                if current_objective < best_objective - 1e-8:
                    best_objective = current_objective
                    best_routes = dict(current_routes)
                    since_best = 0
                else:
                    since_best += 1
        if not accepted_this_iteration:
            since_best += 1

        temperature *= cooling_rate
        if (
            reheat_after > 0
            and since_best >= reheat_after
            and reheats < max_reheats
        ):
            temperature = max(temperature, initial_temperature * reheat_ratio)
            reheats += 1
            since_best = 0

        if iteration % trace_interval == 0 or iteration == max_iterations:
            trace.append((iteration, current_objective, best_objective, temperature))

    annealing_best_objective = best_objective
    polishing_accepted_moves = 0
    if polish_iterations > 0:
        polishing = improving_local_search(
            instance,
            best_routes,
            max_iterations=polish_iterations,
            no_improvement_limit=polish_iterations,
            seed=seed + 1_000_003,
            operator_weights=weights,
        )
        best_routes = polishing.routes
        best_objective = polishing.evaluation.total_travel_minutes
        polishing_accepted_moves = polishing.accepted_moves

    best_evaluation = evaluate_solution(instance, best_routes)
    if not best_evaluation.feasible:
        raise RuntimeError("Simulated Annealing produced an infeasible best solution")
    if abs(best_evaluation.total_travel_minutes - best_objective) > 1e-5:
        raise RuntimeError("Incremental SA objective disagrees with full evaluation")

    return SimulatedAnnealingResult(
        routes=best_routes,
        evaluation=best_evaluation,
        initial_objective=initial_evaluation.total_travel_minutes,
        final_current_objective=current_objective,
        annealing_best_objective=annealing_best_objective,
        iterations=max_iterations,
        initial_temperature=initial_temperature,
        final_temperature=temperature,
        cooling_rate=cooling_rate,
        reheats=reheats,
        accepted_moves=accepted_moves,
        accepted_worsening_moves=accepted_worsening,
        proposed_by_operator=proposed,
        feasible_by_operator=feasible,
        accepted_by_operator=accepted,
        objective_trace=tuple(trace),
        calibration=calibration,
        seed=seed,
        polishing_iterations=polish_iterations,
        polishing_accepted_moves=polishing_accepted_moves,
    )
