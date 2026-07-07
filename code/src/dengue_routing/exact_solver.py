"""Gurobi implementation of the fixed-depot MDVRPTW formulation."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping, Sequence

from .evaluator import evaluate_solution
from .models import ProblemInstance, SolutionEvaluation


@dataclass(frozen=True)
class ExactSolveResult:
    status: str
    objective: float | None
    best_bound: float | None
    mip_gap: float | None
    runtime_seconds: float
    node_count: float
    solution_count: int
    routes: dict[str, tuple[str, ...]] | None
    evaluation: SolutionEvaluation | None
    lazy_cuts_added: int


def _import_gurobi() -> tuple[Any, Any]:
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as error:
        raise RuntimeError(
            "gurobipy is required. Run .venv\\Scripts\\python.exe -m pip "
            "install -r requirements.txt"
        ) from error
    return gp, GRB


def _set_warm_start(
    instance: ProblemInstance,
    x: Any,
    y: Any,
    z: Any,
    warm_routes: Mapping[str, Sequence[str]],
) -> None:
    """Translate route lists into MIP start values."""

    for variable in x.values():
        variable.Start = 0.0
    for variable in y.values():
        variable.Start = 0.0
    for variable in z.values():
        variable.Start = 0.0

    for team in instance.teams:
        route = list(warm_routes.get(team.team_id, ()))
        if not route:
            continue
        z[team.team_id].Start = 1.0
        path = [team.depot_id, *route, team.depot_id]
        for customer_id in route:
            y[customer_id, team.team_id].Start = 1.0
        for origin_id, destination_id in zip(path, path[1:]):
            x[origin_id, destination_id, team.team_id].Start = 1.0


def _extract_routes(
    instance: ProblemInstance, x: Any, threshold: float = 0.5
) -> dict[str, tuple[str, ...]]:
    routes: dict[str, tuple[str, ...]] = {}
    customer_set = set(instance.customer_ids)
    for team in instance.teams:
        depot_id = team.depot_id
        successors: dict[str, str] = {}
        nodes = [depot_id, *instance.customer_ids]
        for origin_id in nodes:
            for destination_id in nodes:
                if origin_id != destination_id:
                    variable = x.get((origin_id, destination_id, team.team_id))
                    if variable is not None and variable.X > threshold:
                        successors[origin_id] = destination_id
        route: list[str] = []
        current_id = successors.get(depot_id)
        seen: set[str] = set()
        while current_id is not None and current_id != depot_id:
            if current_id in seen:
                raise RuntimeError(f"Cycle found while extracting {team.team_id}")
            if current_id not in customer_set:
                raise RuntimeError(f"Unexpected route node {current_id}")
            seen.add(current_id)
            route.append(current_id)
            current_id = successors.get(current_id)
        routes[team.team_id] = tuple(route)
    return routes


def solve_exact(
    instance: ProblemInstance,
    time_limit_seconds: float = 60.0,
    target_mip_gap: float = 0.0,
    warm_routes: Mapping[str, Sequence[str]] | None = None,
    log_to_console: bool = True,
) -> ExactSolveResult:
    """Build and solve the complete formulation from docs/02.

    The returned route lists are independently checked by evaluate_solution.
    """

    gp, GRB = _import_gurobi()
    model = gp.Model(f"mdvrptw_{instance.name}")
    model.Params.TimeLimit = time_limit_seconds
    model.Params.MIPGap = target_mip_gap
    model.Params.LazyConstraints = 1
    model.Params.OutputFlag = 1 if log_to_console else 0

    customers = list(instance.customer_ids)
    nodes = instance.node_by_id
    teams = [team.team_id for team in instance.teams]
    team_by_id = instance.team_by_id

    x: dict[tuple[str, str, str], Any] = {}
    for team_id in teams:
        depot_id = team_by_id[team_id].depot_id
        allowed_nodes = [depot_id, *customers]
        for origin_id in allowed_nodes:
            for destination_id in allowed_nodes:
                if origin_id != destination_id:
                    x[origin_id, destination_id, team_id] = model.addVar(
                        vtype=GRB.BINARY,
                        name=f"x[{origin_id},{destination_id},{team_id}]",
                    )
    y = model.addVars(customers, teams, vtype=GRB.BINARY, name="y")
    z = model.addVars(teams, vtype=GRB.BINARY, name="z")
    a = model.addVars(customers, teams, lb=0.0, vtype=GRB.CONTINUOUS, name="a")

    model.setObjective(
        gp.quicksum(
            instance.travel(origin_id, destination_id) * variable
            for (origin_id, destination_id, _), variable in x.items()
        ),
        GRB.MINIMIZE,
    )

    # Every customer is assigned exactly once.
    for customer_id in customers:
        model.addConstr(
            gp.quicksum(y[customer_id, team_id] for team_id in teams) == 1,
            name=f"assign_once[{customer_id}]",
        )

    # Customer flow and assignment linking.
    for team_id in teams:
        depot_id = team_by_id[team_id].depot_id
        allowed_nodes = [depot_id, *customers]
        for customer_id in customers:
            model.addConstr(
                gp.quicksum(
                    x[customer_id, destination_id, team_id]
                    for destination_id in allowed_nodes
                    if destination_id != customer_id
                )
                == y[customer_id, team_id],
                name=f"outflow[{customer_id},{team_id}]",
            )
            model.addConstr(
                gp.quicksum(
                    x[origin_id, customer_id, team_id]
                    for origin_id in allowed_nodes
                    if origin_id != customer_id
                )
                == y[customer_id, team_id],
                name=f"inflow[{customer_id},{team_id}]",
            )
            model.addConstr(
                y[customer_id, team_id] <= z[team_id],
                name=f"used_link[{customer_id},{team_id}]",
            )

        model.addConstr(
            gp.quicksum(x[depot_id, customer_id, team_id] for customer_id in customers)
            == z[team_id],
            name=f"depot_depart[{team_id}]",
        )
        model.addConstr(
            gp.quicksum(x[customer_id, depot_id, team_id] for customer_id in customers)
            == z[team_id],
            name=f"depot_return[{team_id}]",
        )

    # Identical teams at one depot are interchangeable. Use lower-numbered
    # teams first to reduce avoidable search symmetry.
    teams_by_depot: dict[str, list[str]] = {}
    for team in instance.teams:
        teams_by_depot.setdefault(team.depot_id, []).append(team.team_id)
    for depot_teams in teams_by_depot.values():
        for first, second in zip(sorted(depot_teams), sorted(depot_teams)[1:]):
            model.addConstr(z[first] >= z[second], name=f"team_order[{first},{second}]")

    # Time windows and arc-conditioned time propagation.
    for team_id in teams:
        depot_id = team_by_id[team_id].depot_id
        for customer_id in customers:
            customer = nodes[customer_id]
            model.addConstr(
                a[customer_id, team_id]
                >= customer.earliest_minutes * y[customer_id, team_id],
                name=f"earliest[{customer_id},{team_id}]",
            )
            model.addConstr(
                a[customer_id, team_id]
                <= customer.latest_minutes * y[customer_id, team_id],
                name=f"latest[{customer_id},{team_id}]",
            )
            depot_travel = instance.travel(depot_id, customer_id)
            model.addConstr(
                a[customer_id, team_id]
                >= depot_travel
                - depot_travel * (1 - x[depot_id, customer_id, team_id]),
                name=f"depot_time[{customer_id},{team_id}]",
            )

            return_travel = instance.travel(customer_id, depot_id)
            return_big_m = max(
                0.0,
                customer.latest_minutes
                + customer.service_minutes
                + return_travel
                - instance.shift_minutes,
            )
            model.addConstr(
                a[customer_id, team_id]
                + customer.service_minutes
                + return_travel
                <= instance.shift_minutes
                + return_big_m * (1 - x[customer_id, depot_id, team_id]),
                name=f"return_time[{customer_id},{team_id}]",
            )

        for origin_id in customers:
            origin = nodes[origin_id]
            for destination_id in customers:
                if origin_id == destination_id:
                    continue
                travel = instance.travel(origin_id, destination_id)
                big_m = origin.latest_minutes + origin.service_minutes + travel
                model.addConstr(
                    a[destination_id, team_id]
                    >= a[origin_id, team_id]
                    + origin.service_minutes
                    + travel
                    - big_m * (1 - x[origin_id, destination_id, team_id]),
                    name=f"propagate[{origin_id},{destination_id},{team_id}]",
                )

    if warm_routes is not None:
        warm_evaluation = evaluate_solution(instance, warm_routes)
        if not warm_evaluation.feasible:
            raise ValueError("Warm-start routes must be feasible")
        _set_warm_start(instance, x, y, z, warm_routes)

    model._x = x
    model._customers = customers
    model._teams = teams
    model._lazy_cuts_added = 0

    def lazy_subtour_callback(callback_model: Any, where: int) -> None:
        if where != GRB.Callback.MIPSOL:
            return
        selected = callback_model.cbGetSolution(callback_model._x)
        for team_id in callback_model._teams:
            successor: dict[str, str] = {}
            for (origin_id, destination_id, arc_team), value in selected.items():
                if arc_team == team_id and value > 0.5:
                    successor[origin_id] = destination_id
            depot_id = team_by_id[team_id].depot_id
            globally_seen: set[str] = set()
            for start in callback_model._customers:
                if start in globally_seen or start not in successor:
                    continue
                path: list[str] = []
                position: dict[str, int] = {}
                current = start
                while current != depot_id and current in successor:
                    if current in position:
                        cycle = path[position[current] :]
                        if cycle:
                            callback_model.cbLazy(
                                gp.quicksum(
                                    callback_model._x[i, j, team_id]
                                    for i in cycle
                                    for j in cycle
                                    if i != j
                                )
                                <= len(cycle) - 1
                            )
                            callback_model._lazy_cuts_added += 1
                        break
                    if current in globally_seen:
                        break
                    position[current] = len(path)
                    path.append(current)
                    globally_seen.add(current)
                    current = successor[current]

    started = perf_counter()
    model.optimize(lazy_subtour_callback)
    elapsed = perf_counter() - started

    status_names = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.INTERRUPTED: "INTERRUPTED",
    }
    status = status_names.get(model.Status, f"STATUS_{model.Status}")
    has_solution = model.SolCount > 0
    routes = _extract_routes(instance, x) if has_solution else None
    evaluation = evaluate_solution(instance, routes) if routes is not None else None
    if evaluation is not None and not evaluation.feasible:
        raise RuntimeError(
            "Gurobi incumbent failed independent verification: "
            + "; ".join(evaluation.violations)
        )

    return ExactSolveResult(
        status=status,
        objective=float(model.ObjVal) if has_solution else None,
        best_bound=float(model.ObjBound) if model.Status != GRB.INFEASIBLE else None,
        mip_gap=float(model.MIPGap) if has_solution else None,
        runtime_seconds=elapsed,
        node_count=float(model.NodeCount),
        solution_count=int(model.SolCount),
        routes=routes,
        evaluation=evaluation,
        lazy_cuts_added=int(model._lazy_cuts_added),
    )
