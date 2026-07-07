"""Run a compact, reproducible service-time and staffing sensitivity study."""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengue_routing.constructive import nearest_depot_greedy, priority_first_greedy  # noqa: E402
from dengue_routing.local_search import improving_local_search  # noqa: E402
from dengue_routing.preprocessing import load_instance  # noqa: E402


def scenario_instance(base, name: str, settings: dict):
    multiplier = float(settings["service_multiplier"])
    nodes = tuple(
        replace(node, service_minutes=node.service_minutes * multiplier)
        if node.kind == "CUSTOMER" else node
        for node in base.nodes
    )
    teams = list(base.teams)
    change = settings["team_change"]
    if change == "remove_TEAM_E2":
        teams = [team for team in teams if team.team_id != "TEAM_E2"]
    elif change == "add_TEAM_E3":
        template = next(team for team in teams if team.team_id == "TEAM_E1")
        teams.append(replace(template, team_id="TEAM_E3"))
    elif change != "none":
        raise ValueError(f"Unknown team change: {change}")
    metadata = dict(base.metadata)
    metadata["sensitivity"] = settings
    return replace(base, name=name, nodes=nodes, teams=tuple(teams), metadata=metadata)


def main() -> None:
    config = json.loads((ROOT / "config" / "sensitivity.json").read_text(encoding="utf-8"))
    base = load_instance(ROOT / "data" / "processed" / f"{config['instance']}.json")
    output = ROOT / "outputs" / "sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    constructors = {
        "nearest_depot_greedy": nearest_depot_greedy,
        "priority_first_greedy": priority_first_greedy,
    }
    rows = []
    for scenario, settings in config["scenarios"].items():
        instance = scenario_instance(base, scenario, settings)
        for initial_name, constructor in constructors.items():
            initial = constructor(instance)
            for seed in config["seeds"]:
                started = time.perf_counter()
                result = improving_local_search(
                    instance,
                    initial.routes,
                    max_iterations=int(config["proposals"]),
                    no_improvement_limit=int(config["proposals"]),
                    seed=int(seed),
                )
                runtime = time.perf_counter() - started
                payload = {
                    "scenario": scenario,
                    "settings": settings,
                    "initial_method": initial_name,
                    "seed": seed,
                    "proposals": config["proposals"],
                    "runtime_seconds": runtime,
                    "evaluation": asdict(result.evaluation),
                    "routes": {key: list(value) for key, value in result.routes.items()},
                }
                path = output / f"{scenario}__from_{initial_name}__seed_{seed}.json"
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                rows.append({
                    "scenario": scenario,
                    "teams": len(instance.teams),
                    "service_multiplier": settings["service_multiplier"],
                    "initial_method": initial_name,
                    "seed": seed,
                    "objective": round(result.evaluation.total_travel_minutes, 6),
                    "feasible": result.evaluation.feasible,
                    "max_return_minutes": round(max(route.return_minutes for route in result.evaluation.routes), 6),
                    "minimum_red_slack_minutes": round(min(
                        instance.node_by_id[customer].latest_minutes - start
                        for route in result.evaluation.routes
                        for customer, start in zip(route.stops, route.service_starts)
                        if instance.node_by_id[customer].priority == "RED"
                    ), 6),
                    "runtime_seconds": round(runtime, 6),
                })
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Sensitivity records: {len(rows)} -> {output / 'runs.csv'}")


if __name__ == "__main__":
    main()
