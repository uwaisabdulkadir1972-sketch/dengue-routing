"""Run improving-only local search from both greedy initial solutions."""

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

from dengue_routing.constructive import (  # noqa: E402
    nearest_depot_greedy,
    priority_first_greedy,
)
from dengue_routing.local_search import improving_local_search  # noqa: E402
from dengue_routing.preprocessing import load_instance  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instances",
        nargs="*",
        help="Processed JSON filenames; default runs every instance",
    )
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--stall", type=int, default=2_000)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--tag", default="baseline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    output_directory = ROOT / "outputs" / "local_search" / args.tag
    output_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    constructors = (nearest_depot_greedy, priority_first_greedy)

    processed = ROOT / "data" / "processed"
    paths = (
        [processed / name for name in args.instances]
        if args.instances
        else sorted(processed.glob("*.json"))
    )
    for path in paths:
        instance = load_instance(path)
        for constructor in constructors:
            initial = constructor(instance)
            for seed in seeds:
                started = time.perf_counter()
                result = improving_local_search(
                    instance,
                    initial.routes,
                    max_iterations=args.iterations,
                    no_improvement_limit=args.stall,
                    seed=seed,
                )
                runtime = time.perf_counter() - started
                improvement = (
                    100.0
                    * (initial.evaluation.total_travel_minutes - result.evaluation.total_travel_minutes)
                    / initial.evaluation.total_travel_minutes
                )
                payload = asdict(result)
                payload.update(
                    {
                        "instance": instance.name,
                        "initial_method": initial.method,
                        "initial_objective": initial.evaluation.total_travel_minutes,
                        "runtime_seconds": runtime,
                        "seed": seed,
                    }
                )
                output_path = output_directory / (
                    f"{instance.name}__from_{initial.method}__seed_{seed}.json"
                )
                with output_path.open("w", encoding="utf-8") as file:
                    json.dump(payload, file, indent=2, ensure_ascii=False)
                rows.append(
                    {
                        "instance": instance.name,
                        "clusters": len(instance.customer_ids),
                        "initial_method": initial.method,
                        "initial_travel": round(initial.evaluation.total_travel_minutes, 4),
                        "final_travel": round(result.evaluation.total_travel_minutes, 4),
                        "improvement_pct": round(improvement, 3),
                        "iterations": result.iterations,
                        "accepted_moves": result.accepted_moves,
                        "runtime_seconds": round(runtime, 6),
                        "seed": seed,
                    }
                )
                print(
                    f"{instance.name:38} from={initial.method:24} seed={seed:2d} "
                    f"{initial.evaluation.total_travel_minutes:8.2f} -> "
                    f"{result.evaluation.total_travel_minutes:8.2f} "
                    f"({improvement:5.1f}%) in {runtime:6.2f}s"
                )

    summary = output_directory / "summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary written to {summary}")


if __name__ == "__main__":
    main()
