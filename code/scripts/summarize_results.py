"""Create compact report tables from saved locked and sensitivity runs."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    locked = read(RESULTS / "final_runs.csv")
    grouped = defaultdict(list)
    for row in locked:
        grouped[(row["instance"], row["clusters"], row["algorithm"], row["initial_method"])].append(row)
    summary = []
    for (instance, clusters, algorithm, initial), rows in sorted(grouped.items()):
        objectives = [float(row["objective"]) for row in rows]
        runtimes = [float(row["runtime_seconds"]) for row in rows]
        summary.append({
            "instance": instance, "clusters": clusters, "algorithm": algorithm,
            "initial_method": initial, "runs": len(rows),
            "best_objective": round(min(objectives), 4),
            "mean_objective": round(statistics.mean(objectives), 4),
            "standard_deviation": round(statistics.stdev(objectives), 4),
            "mean_runtime_seconds": round(statistics.mean(runtimes), 4),
            "feasibility_rate": round(sum(row["feasible"].lower() == "true" for row in rows) / len(rows), 4),
        })
    write(RESULTS / "final_results_summary.csv", summary)

    sensitivity = read(RESULTS / "sensitivity_runs.csv")
    grouped = defaultdict(list)
    for row in sensitivity:
        grouped[row["scenario"]].append(row)
    sensitivity_summary = []
    for scenario, rows in grouped.items():
        objectives = [float(row["objective"]) for row in rows]
        returns = [float(row["max_return_minutes"]) for row in rows]
        slack = [float(row["minimum_red_slack_minutes"]) for row in rows]
        sensitivity_summary.append({
            "scenario": scenario, "teams": rows[0]["teams"],
            "service_multiplier": rows[0]["service_multiplier"], "runs": len(rows),
            "best_objective": round(min(objectives), 4),
            "mean_objective": round(statistics.mean(objectives), 4),
            "standard_deviation": round(statistics.stdev(objectives), 4),
            "mean_max_return_minutes": round(statistics.mean(returns), 4),
            "mean_minimum_red_slack_minutes": round(statistics.mean(slack), 4),
            "feasibility_rate": round(sum(row["feasible"].lower() == "true" for row in rows) / len(rows), 4),
        })
    write(RESULTS / "sensitivity_summary.csv", sensitivity_summary)
    print(f"Wrote {len(summary)} locked groups and {len(sensitivity_summary)} sensitivity scenarios")


if __name__ == "__main__":
    main()
