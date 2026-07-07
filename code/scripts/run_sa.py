"""Run repeated Simulated Annealing experiments."""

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
from dengue_routing.preprocessing import load_instance  # noqa: E402
from dengue_routing.simulated_annealing import simulated_annealing  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instances",
        nargs="*",
        help="Processed JSON filenames; default runs every instance",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--calibration-samples", type=int, default=200)
    parser.add_argument("--reheat-after", type=int, default=2_000)
    parser.add_argument("--initial-acceptance", type=float, default=0.80)
    parser.add_argument("--final-temperature-ratio", type=float, default=0.01)
    parser.add_argument("--reheat-ratio", type=float, default=0.20)
    parser.add_argument("--max-reheats", type=int, default=2)
    parser.add_argument("--polish-iterations", type=int, default=0)
    parser.add_argument("--tag", default="baseline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    processed = ROOT / "data" / "processed"
    paths = (
        [processed / name for name in args.instances]
        if args.instances
        else sorted(processed.glob("*.json"))
    )
    output_directory = ROOT / "outputs" / "simulated_annealing" / args.tag
    output_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for path in paths:
        instance = load_instance(path)
        initial_solutions = (
            nearest_depot_greedy(instance),
            priority_first_greedy(instance),
        )
        for initial in initial_solutions:
            for seed in seeds:
                started = time.perf_counter()
                result = simulated_annealing(
                    instance,
                    initial.routes,
                    max_iterations=args.iterations,
                    seed=seed,
                    calibration_samples=args.calibration_samples,
                    reheat_after=args.reheat_after,
                    initial_acceptance_probability=args.initial_acceptance,
                    final_temperature_ratio=args.final_temperature_ratio,
                    reheat_ratio=args.reheat_ratio,
                    max_reheats=args.max_reheats,
                    polish_iterations=args.polish_iterations,
                )
                runtime = time.perf_counter() - started
                improvement = 100.0 * (
                    initial.evaluation.total_travel_minutes
                    - result.evaluation.total_travel_minutes
                ) / initial.evaluation.total_travel_minutes
                payload = asdict(result)
                payload.update(
                    {
                        "instance": instance.name,
                        "initial_method": initial.method,
                        "runtime_seconds": runtime,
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
                        "seed": seed,
                        "initial_travel": round(result.initial_objective, 4),
                        "best_travel": round(result.evaluation.total_travel_minutes, 4),
                        "annealing_best": round(result.annealing_best_objective, 4),
                        "improvement_pct": round(improvement, 3),
                        "accepted_moves": result.accepted_moves,
                        "accepted_worsening": result.accepted_worsening_moves,
                        "initial_temperature": round(result.initial_temperature, 6),
                        "reheats": result.reheats,
                        "runtime_seconds": round(runtime, 6),
                        "initial_acceptance": args.initial_acceptance,
                        "final_temperature_ratio": args.final_temperature_ratio,
                        "polish_iterations": args.polish_iterations,
                    }
                )
                print(
                    f"{instance.name:38} from={initial.method:24} seed={seed:2d} "
                    f"best={result.evaluation.total_travel_minutes:8.2f} "
                    f"uphill={result.accepted_worsening_moves:5d} "
                    f"runtime={runtime:6.2f}s"
                )

    summary = output_directory / "summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary written to {summary}")


if __name__ == "__main__":
    main()
