"""Run both constructive baselines on every processed instance."""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengue_routing.constructive import (  # noqa: E402
    ConstructionError,
    nearest_depot_greedy,
    priority_first_greedy,
)
from dengue_routing.preprocessing import load_instance  # noqa: E402


def main() -> None:
    output_directory = ROOT / "outputs" / "greedy"
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    methods = (nearest_depot_greedy, priority_first_greedy)

    for instance_path in sorted((ROOT / "data" / "processed").glob("*.json")):
        instance = load_instance(instance_path)
        for method in methods:
            start = time.perf_counter()
            try:
                result = method(instance)
                elapsed = time.perf_counter() - start
                solution_path = output_directory / (
                    f"{instance.name}__{result.method}.json"
                )
                payload = {
                    "instance": instance.name,
                    "method": result.method,
                    "routes": {
                        team_id: list(route)
                        for team_id, route in result.routes.items()
                    },
                    "evaluation": asdict(result.evaluation),
                    "details": result.details,
                    "runtime_seconds": elapsed,
                }
                with solution_path.open("w", encoding="utf-8") as file:
                    json.dump(payload, file, indent=2, ensure_ascii=False)
                summary_rows.append(
                    {
                        "instance": instance.name,
                        "clusters": len(instance.customer_ids),
                        "teams": len(instance.teams),
                        "method": result.method,
                        "feasible": True,
                        "travel_minutes": round(
                            result.evaluation.total_travel_minutes, 4
                        ),
                        "runtime_seconds": round(elapsed, 6),
                        "construction_details": json.dumps(result.details),
                        "error": "",
                    }
                )
                print(
                    f"{instance.name:38} {result.method:25} "
                    f"travel={result.evaluation.total_travel_minutes:8.2f} min "
                    f"runtime={elapsed:7.3f}s"
                )
            except ConstructionError as error:
                elapsed = time.perf_counter() - start
                summary_rows.append(
                    {
                        "instance": instance.name,
                        "clusters": len(instance.customer_ids),
                        "teams": len(instance.teams),
                        "method": method.__name__,
                        "feasible": False,
                        "travel_minutes": "",
                        "runtime_seconds": round(elapsed, 6),
                        "construction_details": "",
                        "error": str(error),
                    }
                )
                print(f"{instance.name} {method.__name__} FAILED: {error}")

    summary_path = output_directory / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
