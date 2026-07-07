"""Neighbourhood operators shared by local search and simulated annealing."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .evaluator import evaluate_route
from .models import ProblemInstance


Routes = Mapping[str, Sequence[str]]
PRIORITY_RISK_THRESHOLD_MINUTES = 60.0


@dataclass(frozen=True)
class MoveCandidate:
    operator: str
    routes: dict[str, tuple[str, ...]]
    changed_teams: tuple[str, ...]
    details: dict[str, Any]


def _copy_routes(routes: Routes) -> dict[str, list[str]]:
    return {team_id: list(route) for team_id, route in routes.items()}


def _freeze_routes(routes: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    return {team_id: tuple(route) for team_id, route in routes.items()}


def changed_routes_feasible(
    instance: ProblemInstance,
    routes: Routes,
    changed_teams: Sequence[str],
) -> bool:
    """Check only routes touched by a move, not the whole solution."""

    return all(
        evaluate_route(instance, team_id, routes[team_id]).feasible
        for team_id in set(changed_teams)
    )


def changed_travel_delta(
    instance: ProblemInstance,
    current_routes: Routes,
    candidate: MoveCandidate,
) -> float:
    """Travel delta using only the routes changed by a candidate move."""

    old_travel = sum(
        evaluate_route(instance, team_id, current_routes[team_id]).travel_minutes
        for team_id in candidate.changed_teams
    )
    new_travel = sum(
        evaluate_route(instance, team_id, candidate.routes[team_id]).travel_minutes
        for team_id in candidate.changed_teams
    )
    return new_travel - old_travel


def relocate_move(
    routes: Routes,
    source_team: str,
    source_position: int,
    target_team: str,
    target_position: int,
) -> MoveCandidate | None:
    """Move one customer; target position is measured after removal."""

    candidate = _copy_routes(routes)
    customer_id = candidate[source_team].pop(source_position)
    if target_position < 0 or target_position > len(candidate[target_team]):
        raise IndexError("Invalid relocation target position")
    candidate[target_team].insert(target_position, customer_id)
    frozen = _freeze_routes(candidate)
    if frozen == _freeze_routes(routes):
        return None
    return MoveCandidate(
        operator="relocate",
        routes=frozen,
        changed_teams=tuple(sorted({source_team, target_team})),
        details={
            "customer": customer_id,
            "source_team": source_team,
            "target_team": target_team,
        },
    )


def swap_move(
    routes: Routes,
    first_team: str,
    first_position: int,
    second_team: str,
    second_position: int,
) -> MoveCandidate | None:
    candidate = _copy_routes(routes)
    if first_team == second_team and first_position == second_position:
        return None
    first_customer = candidate[first_team][first_position]
    second_customer = candidate[second_team][second_position]
    candidate[first_team][first_position] = second_customer
    candidate[second_team][second_position] = first_customer
    return MoveCandidate(
        operator="swap",
        routes=_freeze_routes(candidate),
        changed_teams=tuple(sorted({first_team, second_team})),
        details={"first_customer": first_customer, "second_customer": second_customer},
    )


def two_opt_move(
    routes: Routes, team_id: str, start_position: int, end_position: int
) -> MoveCandidate | None:
    """Reverse an inclusive segment within one route."""

    if start_position >= end_position:
        return None
    candidate = _copy_routes(routes)
    candidate[team_id][start_position : end_position + 1] = reversed(
        candidate[team_id][start_position : end_position + 1]
    )
    return MoveCandidate(
        operator="two_opt",
        routes=_freeze_routes(candidate),
        changed_teams=(team_id,),
        details={"start": start_position, "end": end_position},
    )


def or_opt_move(
    routes: Routes,
    source_team: str,
    start_position: int,
    chain_length: int,
    target_team: str,
    target_position: int,
) -> MoveCandidate | None:
    """Move a consecutive chain of two or three customers."""

    if chain_length not in (2, 3):
        raise ValueError("Or-opt chain length must be 2 or 3")
    candidate = _copy_routes(routes)
    chain = candidate[source_team][start_position : start_position + chain_length]
    if len(chain) != chain_length:
        raise IndexError("Or-opt chain extends beyond source route")
    del candidate[source_team][start_position : start_position + chain_length]
    if target_position < 0 or target_position > len(candidate[target_team]):
        raise IndexError("Invalid Or-opt target position")
    candidate[target_team][target_position:target_position] = chain
    frozen = _freeze_routes(candidate)
    if frozen == _freeze_routes(routes):
        return None
    return MoveCandidate(
        operator="or_opt",
        routes=frozen,
        changed_teams=tuple(sorted({source_team, target_team})),
        details={
            "chain": tuple(chain),
            "source_team": source_team,
            "target_team": target_team,
        },
    )


def priority_escalation_move(
    instance: ProblemInstance, routes: Routes
) -> MoveCandidate | None:
    """Move the lowest-slack Red cluster to an earlier feasible service start."""

    nodes = instance.node_by_id
    red_locations: list[tuple[float, str, int, str, float]] = []
    for team_id, route in routes.items():
        schedule = evaluate_route(instance, team_id, route)
        for position, (customer_id, service_start) in enumerate(
            zip(route, schedule.service_starts)
        ):
            node = nodes[customer_id]
            if node.priority == "RED":
                slack = node.latest_minutes - service_start
                red_locations.append(
                    (slack, team_id, position, customer_id, service_start)
                )
    if not red_locations:
        return None

    # Focus the domain-specific move on the currently most at-risk Red node.
    minimum_slack, source_team, source_position, customer_id, current_start = min(
        red_locations
    )
    if minimum_slack > PRIORITY_RISK_THRESHOLD_MINUTES:
        return None
    candidates: list[tuple[float, float, str, int, MoveCandidate]] = []
    for target_team, target_route in routes.items():
        remaining_length = len(target_route) - (1 if target_team == source_team else 0)
        for target_position in range(remaining_length + 1):
            move = relocate_move(
                routes,
                source_team,
                source_position,
                target_team,
                target_position,
            )
            if move is None or not changed_routes_feasible(
                instance, move.routes, move.changed_teams
            ):
                continue
            target_schedule = evaluate_route(
                instance, target_team, move.routes[target_team]
            )
            new_position = move.routes[target_team].index(customer_id)
            new_start = target_schedule.service_starts[new_position]
            if new_start >= current_start - 1e-8:
                continue
            old_travel = sum(
                evaluate_route(instance, team_id, routes[team_id]).travel_minutes
                for team_id in move.changed_teams
            )
            new_travel = sum(
                evaluate_route(instance, team_id, move.routes[team_id]).travel_minutes
                for team_id in move.changed_teams
            )
            candidates.append(
                (new_start, new_travel - old_travel, target_team, target_position, move)
            )
    if not candidates:
        return None
    _, _, _, _, best_move = min(candidates, key=lambda item: item[:4])
    details = dict(best_move.details)
    details.update({"priority_customer": customer_id, "old_start": current_start})
    return MoveCandidate(
        operator="priority_escalation",
        routes=best_move.routes,
        changed_teams=best_move.changed_teams,
        details=details,
    )


def _random_relocate(
    instance: ProblemInstance, routes: Routes, rng: random.Random
) -> MoveCandidate | None:
    source_teams = [team_id for team_id, route in routes.items() if route]
    if not source_teams:
        return None
    source_team = rng.choice(source_teams)
    source_position = rng.randrange(len(routes[source_team]))
    target_team = rng.choice(list(routes))
    target_length = len(routes[target_team]) - (1 if target_team == source_team else 0)
    target_position = rng.randrange(target_length + 1)
    return relocate_move(
        routes, source_team, source_position, target_team, target_position
    )


def _random_swap(
    instance: ProblemInstance, routes: Routes, rng: random.Random
) -> MoveCandidate | None:
    locations = [
        (team_id, position)
        for team_id, route in routes.items()
        for position in range(len(route))
    ]
    if len(locations) < 2:
        return None
    first, second = rng.sample(locations, 2)
    return swap_move(routes, first[0], first[1], second[0], second[1])


def _random_two_opt(
    instance: ProblemInstance, routes: Routes, rng: random.Random
) -> MoveCandidate | None:
    eligible = [team_id for team_id, route in routes.items() if len(route) >= 2]
    if not eligible:
        return None
    team_id = rng.choice(eligible)
    start, end = sorted(rng.sample(range(len(routes[team_id])), 2))
    return two_opt_move(routes, team_id, start, end)


def _random_or_opt(
    instance: ProblemInstance, routes: Routes, rng: random.Random
) -> MoveCandidate | None:
    lengths = [length for length in (2, 3) if any(len(route) >= length for route in routes.values())]
    if not lengths:
        return None
    chain_length = rng.choice(lengths)
    source_team = rng.choice(
        [team_id for team_id, route in routes.items() if len(route) >= chain_length]
    )
    start = rng.randrange(len(routes[source_team]) - chain_length + 1)
    target_team = rng.choice(list(routes))
    target_length = len(routes[target_team]) - (
        chain_length if target_team == source_team else 0
    )
    target_position = rng.randrange(target_length + 1)
    return or_opt_move(
        routes,
        source_team,
        start,
        chain_length,
        target_team,
        target_position,
    )


RANDOM_OPERATORS = {
    "relocate": _random_relocate,
    "swap": _random_swap,
    "two_opt": _random_two_opt,
    "or_opt": _random_or_opt,
}


def random_feasible_neighbor(
    instance: ProblemInstance,
    routes: Routes,
    rng: random.Random,
    operator: str,
    max_attempts: int = 30,
) -> MoveCandidate | None:
    """Generate one feasible neighbour, checking only affected routes."""

    if operator == "priority_escalation":
        return priority_escalation_move(instance, routes)
    if operator not in RANDOM_OPERATORS:
        raise ValueError(f"Unknown operator: {operator}")
    generator = RANDOM_OPERATORS[operator]
    for _ in range(max_attempts):
        move = generator(instance, routes, rng)
        if move is not None and changed_routes_feasible(
            instance, move.routes, move.changed_teams
        ):
            return move
    return None
