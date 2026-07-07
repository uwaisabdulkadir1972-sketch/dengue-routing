"""Independent feasibility and objective calculations for routing solutions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from .models import ProblemInstance, RouteSchedule, SolutionEvaluation

TOLERANCE = 1e-8


def evaluate_route(
    instance: ProblemInstance, team_id: str, stops: Sequence[str]
) -> RouteSchedule:
    """Propagate one route's clock from its home depot and back again."""

    team = instance.team_by_id[team_id]
    nodes = instance.node_by_id
    customer_set = set(instance.customer_ids)

    invalid = [stop for stop in stops if stop not in customer_set]
    if invalid:
        raise ValueError(f"Route contains non-customer nodes: {invalid}")

    current_time = 0.0
    previous_id = team.depot_id
    travel_total = 0.0
    waiting_total = 0.0
    lateness_total = 0.0
    service_starts: list[float] = []
    violations: list[str] = []

    for customer_id in stops:
        node = nodes[customer_id]
        travel = instance.travel(previous_id, customer_id)
        arrival = current_time + travel
        service_start = max(arrival, node.earliest_minutes)
        waiting_total += service_start - arrival
        travel_total += travel
        lateness = max(0.0, service_start - node.latest_minutes)
        lateness_total += lateness
        if lateness > TOLERANCE:
            violations.append(
                f"{customer_id} starts {lateness:.2f} minutes after its deadline"
            )
        service_starts.append(service_start)
        current_time = service_start + node.service_minutes
        previous_id = customer_id

    return_travel = instance.travel(previous_id, team.depot_id)
    travel_total += return_travel
    return_time = current_time + return_travel
    overtime = max(0.0, return_time - instance.shift_minutes)
    if overtime > TOLERANCE:
        violations.append(
            f"{team_id} returns {overtime:.2f} minutes after shift end"
        )

    return RouteSchedule(
        team_id=team_id,
        stops=tuple(stops),
        service_starts=tuple(service_starts),
        return_minutes=return_time,
        travel_minutes=travel_total,
        waiting_minutes=waiting_total,
        total_lateness_minutes=lateness_total,
        shift_overtime_minutes=overtime,
        feasible=not violations,
        violations=tuple(violations),
    )


def evaluate_solution(
    instance: ProblemInstance, routes: Mapping[str, Sequence[str]]
) -> SolutionEvaluation:
    """Check structure, feasibility, and objective for a complete solution."""

    known_teams = set(instance.team_by_id)
    supplied_teams = set(routes)
    violations: list[str] = []

    unknown_teams = sorted(supplied_teams - known_teams)
    if unknown_teams:
        violations.append(f"Unknown teams supplied: {unknown_teams}")

    flattened = [
        stop
        for team_id, route in routes.items()
        if team_id in known_teams
        for stop in route
    ]
    expected = set(instance.customer_ids)
    counts = Counter(flattened)
    unknown_nodes = sorted(set(flattened) - expected)
    if unknown_nodes:
        violations.append(f"Unknown customer nodes supplied: {unknown_nodes}")
    missing = sorted(expected - set(flattened))
    if missing:
        violations.append(f"Missing customers: {missing}")
    duplicates = sorted(node_id for node_id, count in counts.items() if count > 1)
    if duplicates:
        violations.append(f"Customers visited more than once: {duplicates}")

    schedules: list[RouteSchedule] = []
    for team in instance.teams:
        route = tuple(routes.get(team.team_id, ()))
        if any(stop not in expected for stop in route):
            continue
        schedules.append(evaluate_route(instance, team.team_id, route))

    total_travel = sum(route.travel_minutes for route in schedules)
    total_lateness = sum(route.total_lateness_minutes for route in schedules)
    total_overtime = sum(route.shift_overtime_minutes for route in schedules)
    route_violations = [
        violation for route in schedules for violation in route.violations
    ]
    all_violations = tuple(violations + route_violations)

    return SolutionEvaluation(
        routes=tuple(schedules),
        total_travel_minutes=total_travel,
        total_lateness_minutes=total_lateness,
        total_overtime_minutes=total_overtime,
        feasible=not all_violations,
        violations=all_violations,
    )
