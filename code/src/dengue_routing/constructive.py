"""Constructive heuristics used as baselines and metaheuristic starting points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .evaluator import evaluate_route, evaluate_solution
from .models import ProblemInstance, SolutionEvaluation


class ConstructionError(RuntimeError):
    """Raised when a greedy method cannot insert every customer feasibly."""


@dataclass(frozen=True)
class ConstructionResult:
    method: str
    routes: dict[str, tuple[str, ...]]
    evaluation: SolutionEvaluation
    details: dict[str, Any]


def insertion_travel_delta(
    instance: ProblemInstance,
    team_id: str,
    route: list[str],
    customer_id: str,
    position: int,
) -> float:
    """Extra travel caused by inserting a customer at one route position."""

    depot_id = instance.team_by_id[team_id].depot_id
    previous_id = depot_id if position == 0 else route[position - 1]
    next_id = depot_id if position == len(route) else route[position]
    return (
        instance.travel(previous_id, customer_id)
        + instance.travel(customer_id, next_id)
        - instance.travel(previous_id, next_id)
    )


def best_feasible_insertion(
    instance: ProblemInstance,
    routes: dict[str, list[str]],
    customer_id: str,
    allowed_team_ids: Iterable[str] | None = None,
    minimum_positions: dict[str, int] | None = None,
    load_balance_weight: float = 0.0,
) -> tuple[str, int, float] | None:
    """Find the least-extra-travel insertion that preserves route feasibility."""

    team_ids = (
        list(allowed_team_ids)
        if allowed_team_ids is not None
        else [team.team_id for team in instance.teams]
    )
    minimum_positions = minimum_positions or {}
    candidates: list[tuple[float, float, str, int]] = []
    for team_id in team_ids:
        route = routes[team_id]
        first_position = minimum_positions.get(team_id, 0)
        for position in range(first_position, len(route) + 1):
            delta = insertion_travel_delta(
                instance, team_id, route, customer_id, position
            )
            candidate_route = route.copy()
            candidate_route.insert(position, customer_id)
            schedule = evaluate_route(instance, team_id, candidate_route)
            if schedule.feasible:
                # Squaring utilization increasingly discourages filling an
                # already-long route while other teams remain lightly loaded.
                load_term = (
                    load_balance_weight
                    * schedule.return_minutes**2
                    / instance.shift_minutes
                )
                candidates.append((delta + load_term, delta, team_id, position))

    # Deterministic tie-breaking makes experiments reproducible.
    if not candidates:
        return None
    _, delta, team_id, position = min(candidates)
    return team_id, position, delta


def _nearest_depot_by_customer(instance: ProblemInstance) -> dict[str, str]:
    depot_ids = sorted({team.depot_id for team in instance.teams})
    return {
        customer_id: min(
            depot_ids,
            key=lambda depot_id: (instance.travel(depot_id, customer_id), depot_id),
        )
        for customer_id in instance.customer_ids
    }


def nearest_depot_greedy(instance: ProblemInstance) -> ConstructionResult:
    """Assign to the nearest depot, then grow team routes by nearest neighbour.

    If strict nearest-depot assignment cannot place a remaining customer, the
    method uses a documented cross-depot feasible-insertion repair.
    """

    routes = {team.team_id: [] for team in instance.teams}
    teams_by_depot: dict[str, list[str]] = {}
    for team in instance.teams:
        teams_by_depot.setdefault(team.depot_id, []).append(team.team_id)
    nearest_depot = _nearest_depot_by_customer(instance)
    unassigned_by_depot = {
        depot_id: {
            customer_id
            for customer_id, assigned_depot in nearest_depot.items()
            if assigned_depot == depot_id
        }
        for depot_id in teams_by_depot
    }
    repair_pool: set[str] = set()

    for depot_id, team_ids in sorted(teams_by_depot.items()):
        unassigned = unassigned_by_depot[depot_id]
        while unassigned:
            append_candidates: list[tuple[float, float, str, str]] = []
            for team_id in team_ids:
                route = routes[team_id]
                previous_id = route[-1] if route else depot_id
                for customer_id in unassigned:
                    candidate_route = route + [customer_id]
                    if evaluate_route(instance, team_id, candidate_route).feasible:
                        direct_travel = instance.travel(previous_id, customer_id)
                        return_aware_delta = insertion_travel_delta(
                            instance,
                            team_id,
                            route,
                            customer_id,
                            len(route),
                        )
                        append_candidates.append(
                            (direct_travel, return_aware_delta, team_id, customer_id)
                        )
            if append_candidates:
                _, _, team_id, customer_id = min(append_candidates)
                routes[team_id].append(customer_id)
                unassigned.remove(customer_id)
                continue

            # Appending may fail even though insertion earlier in a route works.
            insertion_candidates: list[tuple[float, str, int, str]] = []
            for customer_id in unassigned:
                insertion = best_feasible_insertion(
                    instance, routes, customer_id, allowed_team_ids=team_ids
                )
                if insertion is not None:
                    team_id, position, delta = insertion
                    insertion_candidates.append(
                        (delta, team_id, position, customer_id)
                    )
            if insertion_candidates:
                _, team_id, position, customer_id = min(insertion_candidates)
                routes[team_id].insert(position, customer_id)
                unassigned.remove(customer_id)
                continue

            repair_pool.update(unassigned)
            break

    # Repair allows another depot to take customers that strict partitioning
    # could not accommodate. Tight deadlines are attempted first.
    nodes = instance.node_by_id
    for customer_id in sorted(
        repair_pool,
        key=lambda item: (
            nodes[item].latest_minutes,
            -(nodes[item].case_size or 0),
            item,
        ),
    ):
        insertion = best_feasible_insertion(instance, routes, customer_id)
        if insertion is None:
            raise ConstructionError(
                f"Nearest-depot greedy cannot feasibly insert {customer_id}"
            )
        team_id, position, _ = insertion
        routes[team_id].insert(position, customer_id)

    evaluation = evaluate_solution(instance, routes)
    if not evaluation.feasible:
        raise ConstructionError(
            "Nearest-depot construction ended infeasible: "
            + "; ".join(evaluation.violations)
        )
    return ConstructionResult(
        method="nearest_depot_greedy",
        routes={team_id: tuple(route) for team_id, route in routes.items()},
        evaluation=evaluation,
        details={"cross_depot_repair_customers": len(repair_pool)},
    )


def _priority_first_attempt(
    instance: ProblemInstance, load_balance_weight: float
) -> ConstructionResult:
    """Insert urgent customers first using cheapest feasible insertion.

    Yellow customers cannot be inserted before the existing Red prefix on a
    route. This preserves the proposal's intended Red-first construction.
    """

    routes = {team.team_id: [] for team in instance.teams}
    nodes = instance.node_by_id
    ordered_customers = sorted(
        instance.customer_ids,
        key=lambda customer_id: (
            nodes[customer_id].latest_minutes,
            -(nodes[customer_id].case_size or 0),
            customer_id,
        ),
    )

    for customer_id in ordered_customers:
        node = nodes[customer_id]
        minimum_positions: dict[str, int] = {}
        if node.priority != "RED":
            for team_id, route in routes.items():
                red_prefix_length = 0
                for existing_id in route:
                    if nodes[existing_id].priority != "RED":
                        break
                    red_prefix_length += 1
                minimum_positions[team_id] = red_prefix_length
        insertion = best_feasible_insertion(
            instance,
            routes,
            customer_id,
            minimum_positions=minimum_positions,
            load_balance_weight=load_balance_weight,
        )
        if insertion is None:
            raise ConstructionError(
                f"Priority-first greedy cannot feasibly insert {customer_id}"
            )
        team_id, position, _ = insertion
        routes[team_id].insert(position, customer_id)

    evaluation = evaluate_solution(instance, routes)
    if not evaluation.feasible:
        raise ConstructionError(
            "Priority-first construction ended infeasible: "
            + "; ".join(evaluation.violations)
        )
    return ConstructionResult(
        method="priority_first_greedy",
        routes={team_id: tuple(route) for team_id, route in routes.items()},
        evaluation=evaluation,
        details={"load_balance_weight": load_balance_weight},
    )


def priority_first_greedy(instance: ProblemInstance) -> ConstructionResult:
    """Run deterministic Red-first insertion with increasing load balancing.

    A zero weight is pure cheapest insertion. If that reaches a greedy dead
    end, stronger weights spread work across teams and the first successful
    construction is returned.
    """

    errors: list[str] = []
    for load_balance_weight in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
        try:
            return _priority_first_attempt(instance, load_balance_weight)
        except ConstructionError as error:
            errors.append(f"weight={load_balance_weight}: {error}")
    raise ConstructionError("All priority-first attempts failed; " + " | ".join(errors))
