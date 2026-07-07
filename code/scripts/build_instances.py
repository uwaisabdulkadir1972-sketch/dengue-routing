"""Build reproducible JSON instances from the supplied source datasets."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengue_routing.preprocessing import (  # noqa: E402
    build_historical_instance,
    build_live_instance,
    load_config,
    save_instance,
)


def main() -> None:
    config = load_config(ROOT / "config" / "default.json")
    raw = ROOT / "data" / "raw"
    processed = ROOT / "data" / "processed"
    offices = raw / "nea_offices_2025-08.geojson"

    instances = [
        build_live_instance(
            raw / "dengue_clusters_2026-06-26.geojson", offices, config
        )
    ]
    for filename in (
        "161024-clusters.csv",
        "151019-clusters.csv",
        "200320-clusters.csv",
        "160126-clusters.csv",
    ):
        instances.append(
            build_historical_instance(
                raw / "historical_cluster_data.zip",
                filename,
                offices,
                config,
                team_count=int(config["historical_team_counts"][filename]),
            )
        )

    for instance in instances:
        output = processed / f"{instance.name}.json"
        save_instance(instance, output)
        red = sum(
            node.priority == "RED"
            for node in instance.nodes
            if node.kind == "CUSTOMER"
        )
        print(
            f"Built {instance.name}: {len(instance.customer_ids)} clusters "
            f"({red} Red), {len(instance.teams)} teams -> {output.name}"
        )


if __name__ == "__main__":
    main()
