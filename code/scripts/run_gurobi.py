"""Solve a processed instance with Gurobi and save benchmark statistics."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengue_routing.constructive import nearest_depot_greedy  # noqa: E402
from dengue_routing.exact_solver import solve_exact  # noqa: E402
from dengue_routing.preprocessing import load_instance  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("instance", help="Processed JSON filename or full path")
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--mip-gap", type=float, default=0.0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--warm-start-json", help="Saved result JSON containing routes")
    parser.add_argument("--tag", default="gurobi")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    instance_path = Path(args.instance)
    if not instance_path.is_absolute():
        instance_path = ROOT / "data" / "processed" / instance_path
    instance = load_instance(instance_path)
    if args.warm_start_json:
        warm_path = Path(args.warm_start_json)
        if not warm_path.is_absolute():
            warm_path = ROOT / warm_path
        with warm_path.open("r", encoding="utf-8") as file:
            warm_routes = json.load(file)["routes"]
    else:
        warm_routes = nearest_depot_greedy(instance).routes
    result = solve_exact(
        instance,
        time_limit_seconds=args.time_limit,
        target_mip_gap=args.mip_gap,
        warm_routes=warm_routes,
        log_to_console=not args.quiet,
    )
    output_directory = ROOT / "outputs" / "gurobi"
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / f"{instance.name}__{args.tag}.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(result), file, indent=2, ensure_ascii=False)
    print(
        f"status={result.status} objective={result.objective} "
        f"bound={result.best_bound} gap={result.mip_gap} "
        f"runtime={result.runtime_seconds:.3f}s cuts={result.lazy_cuts_added}"
    )
    print(f"Result written to {output_path}")


if __name__ == "__main__":
    main()
