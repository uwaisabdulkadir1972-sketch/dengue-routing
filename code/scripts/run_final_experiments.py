"""Run the locked final experiment matrix with per-run checkpointing."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengue_routing.constructive import nearest_depot_greedy, priority_first_greedy  # noqa: E402
from dengue_routing.local_search import improving_local_search  # noqa: E402
from dengue_routing.preprocessing import load_instance  # noqa: E402
from dengue_routing.simulated_annealing import simulated_annealing  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instances",
        nargs="*",
        help="Instance names without .json; default runs the locked full matrix",
    )
    return parser.parse_args()


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    temporary.replace(path)


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summary_row(payload: dict, result_path: Path) -> dict[str, object]:
    return {
        "instance": payload["instance"],
        "clusters": payload["clusters"],
        "algorithm": payload["algorithm"],
        "initial_method": payload["initial_method"],
        "seed": payload["seed"],
        "proposals": payload["proposals"],
        "objective": round(payload["evaluation"]["total_travel_minutes"], 6),
        "runtime_seconds": round(payload["runtime_seconds"], 6),
        "feasible": payload["evaluation"]["feasible"],
        "accepted_moves": payload["accepted_moves"],
        "accepted_worsening": payload.get("accepted_worsening", 0),
        "result_file": str(result_path.relative_to(ROOT)),
    }


def main() -> None:
    args = parse_args()
    with (ROOT / "config" / "final_experiments.json").open("r", encoding="utf-8") as file:
        protocol = json.load(file)
    selected = set(args.instances or protocol["instances"])
    output_root = ROOT / "outputs" / "final_experiments"
    summary_path = output_root / "runs.csv"
    rows_by_file: dict[str, dict[str, object]] = {}
    if output_root.exists():
        for existing_path in output_root.rglob("*.json"):
            with existing_path.open("r", encoding="utf-8") as file:
                existing_payload = json.load(file)
            rows_by_file[str(existing_path.resolve())] = summary_row(
                existing_payload, existing_path
            )

    constructors = {
        "nearest_depot_greedy": nearest_depot_greedy,
        "priority_first_greedy": priority_first_greedy,
    }
    for instance_name, instance_settings in protocol["instances"].items():
        if instance_name not in selected:
            continue
        instance = load_instance(ROOT / "data" / "processed" / f"{instance_name}.json")
        proposals = int(instance_settings["proposals"])
        initial_routes = {}
        for name, constructor in constructors.items():
            cached_path = ROOT / "outputs" / "greedy" / f"{instance_name}__{name}.json"
            if cached_path.exists():
                with cached_path.open("r", encoding="utf-8") as file:
                    cached = json.load(file)
                initial_routes[name] = {
                    team_id: tuple(route) for team_id, route in cached["routes"].items()
                }
            else:
                initial_routes[name] = constructor(instance).routes
        for initial_name, routes in initial_routes.items():
            for seed in protocol["seeds"]:
                for algorithm in protocol["algorithms"]:
                    result_path = (
                        output_root
                        / instance_name
                        / f"{algorithm}__from_{initial_name}__seed_{seed}.json"
                    )
                    if result_path.exists():
                        continue

                    started = time.perf_counter()
                    if algorithm == "improving_local_search":
                        result = improving_local_search(
                            instance,
                            routes,
                            max_iterations=proposals,
                            no_improvement_limit=proposals,
                            seed=seed,
                        )
                        accepted_worsening = 0
                    elif algorithm == "simulated_annealing":
                        sa = protocol["sa"]
                        result = simulated_annealing(
                            instance,
                            routes,
                            max_iterations=proposals,
                            seed=seed,
                            initial_acceptance_probability=float(sa["initial_uphill_acceptance"]),
                            final_temperature_ratio=float(sa["final_temperature_ratio"]),
                            calibration_samples=int(sa["calibration_samples"]),
                            reheat_after=max(1, int(proposals * float(sa["reheat_after_fraction"]))),
                            reheat_ratio=float(sa["reheat_ratio"]),
                            max_reheats=int(sa["max_reheats"]),
                        )
                        accepted_worsening = result.accepted_worsening_moves
                    else:
                        raise ValueError(f"Unsupported algorithm: {algorithm}")
                    runtime = time.perf_counter() - started
                    payload = {
                        "instance": instance.name,
                        "clusters": len(instance.customer_ids),
                        "algorithm": algorithm,
                        "initial_method": initial_name,
                        "seed": seed,
                        "proposals": proposals,
                        "runtime_seconds": runtime,
                        "accepted_moves": result.accepted_moves,
                        "accepted_worsening": accepted_worsening,
                        "evaluation": asdict(result.evaluation),
                        "routes": {key: list(value) for key, value in result.routes.items()},
                    }
                    save_json(result_path, payload)
                    rows_by_file[str(result_path.resolve())] = summary_row(
                        payload, result_path
                    )
                    write_summary(summary_path, list(rows_by_file.values()))
                    print(
                        f"{instance.name:38} {algorithm:24} from={initial_name:24} "
                        f"seed={seed:2d} objective={result.evaluation.total_travel_minutes:9.3f} "
                        f"runtime={runtime:7.2f}s",
                        flush=True,
                    )

    rows = list(rows_by_file.values())
    rows.sort(
        key=lambda row: (
            str(row["instance"]),
            str(row["algorithm"]),
            str(row["initial_method"]),
            int(row["seed"]),
        )
    )
    if rows:
        write_summary(summary_path, rows)
    print(f"Final experiment records: {len(rows)} -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
