"""Convert supplied GeoJSON and historical CSV snapshots into model instances."""

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .models import Node, ProblemInstance, Team

EARTH_RADIUS_KM = 6371.0088


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _ring_centroid(coordinates: list[list[float]]) -> tuple[float, float, float]:
    """Return longitude, latitude, and metric area for one polygon ring.

    An equirectangular local projection is sufficiently accurate over Singapore
    and avoids averaging polygon vertices, which can bias irregular shapes.
    """

    if len(coordinates) < 3:
        raise ValueError("A polygon ring needs at least three coordinates")
    mean_lat_rad = math.radians(
        sum(point[1] for point in coordinates) / len(coordinates)
    )
    projected = [
        (
            EARTH_RADIUS_KM * math.radians(point[0]) * math.cos(mean_lat_rad),
            EARTH_RADIUS_KM * math.radians(point[1]),
        )
        for point in coordinates
    ]
    twice_area = 0.0
    centroid_x_numerator = 0.0
    centroid_y_numerator = 0.0
    for index, (x1, y1) in enumerate(projected):
        x2, y2 = projected[(index + 1) % len(projected)]
        cross = x1 * y2 - x2 * y1
        twice_area += cross
        centroid_x_numerator += (x1 + x2) * cross
        centroid_y_numerator += (y1 + y2) * cross
    if abs(twice_area) < 1e-12:
        longitude = sum(point[0] for point in coordinates) / len(coordinates)
        latitude = sum(point[1] for point in coordinates) / len(coordinates)
        return longitude, latitude, 0.0
    centroid_x = centroid_x_numerator / (3.0 * twice_area)
    centroid_y = centroid_y_numerator / (3.0 * twice_area)
    longitude = math.degrees(
        centroid_x / (EARTH_RADIUS_KM * math.cos(mean_lat_rad))
    )
    latitude = math.degrees(centroid_y / EARTH_RADIUS_KM)
    return longitude, latitude, abs(twice_area) / 2.0


def geometry_centroid(geometry: dict[str, Any]) -> tuple[float, float]:
    geometry_type = geometry["type"]
    if geometry_type == "Point":
        longitude, latitude = geometry["coordinates"]
        return float(latitude), float(longitude)
    if geometry_type == "Polygon":
        longitude, latitude, _ = _ring_centroid(geometry["coordinates"][0])
        return latitude, longitude
    if geometry_type == "MultiPolygon":
        candidates = [
            _ring_centroid(polygon[0]) for polygon in geometry["coordinates"]
        ]
        longitude, latitude, _ = max(candidates, key=lambda value: value[2])
        return latitude, longitude
    raise ValueError(f"Unsupported geometry type: {geometry_type}")


def haversine_km(origin: Node, destination: Node) -> float:
    lat1, lon1 = math.radians(origin.latitude), math.radians(origin.longitude)
    lat2, lon2 = math.radians(destination.latitude), math.radians(destination.longitude)
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    value = (
        math.sin(delta_lat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(value))


def build_estimated_travel_matrix(
    nodes: tuple[Node, ...], road_factor: float, speed_kmh: float
) -> tuple[tuple[float, ...], ...]:
    if road_factor <= 0 or speed_kmh <= 0:
        raise ValueError("Road factor and speed must be positive")
    rows: list[tuple[float, ...]] = []
    for origin in nodes:
        row = []
        for destination in nodes:
            if origin.node_id == destination.node_id:
                row.append(0.0)
            else:
                minutes = haversine_km(origin, destination) * road_factor / speed_kmh * 60.0
                row.append(round(minutes, 4))
        rows.append(tuple(row))
    return tuple(rows)


def _priority_fields(case_size: int, config: dict[str, Any]) -> tuple[str, float, float]:
    if case_size >= int(config["red_case_threshold"]):
        return (
            "RED",
            float(config["red_service_minutes"]),
            float(config["red_deadline_minutes"]),
        )
    return (
        "YELLOW",
        float(config["yellow_service_minutes"]),
        float(config["yellow_deadline_minutes"]),
    )


def _load_depots_and_teams(
    office_geojson_path: Path, config: dict[str, Any]
) -> tuple[list[Node], tuple[Team, ...]]:
    with office_geojson_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    features_by_name = {
        feature["properties"]["NAME"]: feature for feature in data["features"]
    }
    depots: list[Node] = []
    for depot_id, office_name in config["selected_depots"].items():
        if office_name not in features_by_name:
            raise ValueError(f"Selected depot not found: {office_name}")
        feature = features_by_name[office_name]
        latitude, longitude = geometry_centroid(feature["geometry"])
        depots.append(
            Node(
                node_id=depot_id,
                name=office_name,
                kind="DEPOT",
                latitude=latitude,
                longitude=longitude,
                latest_minutes=float(config["shift_minutes"]),
            )
        )
    teams = tuple(
        Team(team_id=team_id, depot_id=depot_id)
        for team_id, depot_id in config["teams"].items()
    )
    return depots, teams


def _balanced_teams(depots: list[Node], team_count: int) -> tuple[Team, ...]:
    """Create a transparent near-even staffing scenario across depots."""

    if team_count < 1:
        raise ValueError("At least one team is required")
    counters = {depot.node_id: 0 for depot in depots}
    teams: list[Team] = []
    for index in range(team_count):
        depot_id = depots[index % len(depots)].node_id
        counters[depot_id] += 1
        short_name = depot_id.removeprefix("D_")
        teams.append(
            Team(
                team_id=f"TEAM_{short_name}_{counters[depot_id]}",
                depot_id=depot_id,
            )
        )
    return tuple(teams)


def _finish_instance(
    name: str,
    customers: list[Node],
    depots: list[Node],
    teams: tuple[Team, ...],
    config: dict[str, Any],
    metadata: dict[str, Any],
) -> ProblemInstance:
    nodes = tuple(depots + customers)
    matrix = build_estimated_travel_matrix(
        nodes,
        road_factor=float(config["road_distance_factor"]),
        speed_kmh=float(config["average_driving_speed_kmh"]),
    )
    return ProblemInstance(
        name=name,
        nodes=nodes,
        customer_ids=tuple(node.node_id for node in customers),
        teams=teams,
        travel_minutes=matrix,
        shift_minutes=float(config["shift_minutes"]),
        metadata=metadata,
    )


def build_live_instance(
    cluster_geojson_path: Path,
    office_geojson_path: Path,
    config: dict[str, Any],
) -> ProblemInstance:
    depots, teams = _load_depots_and_teams(office_geojson_path, config)
    with cluster_geojson_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    customers: list[Node] = []
    for feature in data["features"]:
        properties = feature["properties"]
        case_size = int(properties["CASE_SIZE"])
        priority, service, latest = _priority_fields(case_size, config)
        latitude, longitude = geometry_centroid(feature["geometry"])
        customers.append(
            Node(
                node_id=f"C_{properties['OBJECTID']}",
                name=properties["LOCALITY"],
                kind="CUSTOMER",
                latitude=latitude,
                longitude=longitude,
                service_minutes=service,
                earliest_minutes=0.0,
                latest_minutes=latest,
                priority=priority,
                case_size=case_size,
            )
        )
    return _finish_instance(
        name="live_2026_06_26_17_clusters",
        customers=customers,
        depots=depots,
        teams=teams,
        config=config,
        metadata={
            "source": cluster_geojson_path.name,
            "travel_time_method": "haversine_x_road_factor_divided_by_speed",
            "cluster_count": len(customers),
        },
    )


def build_historical_instance(
    historical_zip_path: Path,
    snapshot_filename: str,
    office_geojson_path: Path,
    config: dict[str, Any],
    team_count: int | None = None,
) -> ProblemInstance:
    depots, teams = _load_depots_and_teams(office_geojson_path, config)
    if team_count is not None:
        teams = _balanced_teams(depots, team_count)
    archive_name = f"sgcharts/csv/{snapshot_filename}"
    with zipfile.ZipFile(historical_zip_path) as archive:
        with archive.open(archive_name) as raw_file:
            text_file = io.TextIOWrapper(raw_file, encoding="utf-8-sig", newline="")
            rows = list(csv.reader(text_file))

    grouped: dict[str, list[list[str]]] = defaultdict(list)
    for row in rows:
        if len(row) != 9:
            continue
        try:
            latitude, longitude = float(row[2]), float(row[3])
        except ValueError:
            continue
        if not (1.1 <= latitude <= 1.5 and 103.55 <= longitude <= 104.1):
            continue
        grouped[row[4]].append(row)

    customers: list[Node] = []
    for cluster_number, cluster_rows in sorted(grouped.items(), key=lambda item: int(item[0])):
        location_cases = [max(0, int(float(row[0]))) for row in cluster_rows]
        weights = [value if value > 0 else 1 for value in location_cases]
        weight_total = sum(weights)
        latitude = sum(float(row[2]) * weight for row, weight in zip(cluster_rows, weights)) / weight_total
        longitude = sum(float(row[3]) * weight for row, weight in zip(cluster_rows, weights)) / weight_total
        recent_values = [int(float(row[5])) for row in cluster_rows]
        total_values = [int(float(row[6])) for row in cluster_rows]
        recent = max(recent_values)
        case_size = recent if recent >= 0 else max(total_values)
        priority, service, latest = _priority_fields(case_size, config)
        customers.append(
            Node(
                node_id=f"C_H_{cluster_number}",
                name=f"Historical cluster {cluster_number} ({len(cluster_rows)} locations)",
                kind="CUSTOMER",
                latitude=latitude,
                longitude=longitude,
                service_minutes=service,
                earliest_minutes=0.0,
                latest_minutes=latest,
                priority=priority,
                case_size=case_size,
            )
        )

    snapshot_date = snapshot_filename.split("-")[0]
    return _finish_instance(
        name=f"historical_{snapshot_date}_{len(customers)}_clusters",
        customers=customers,
        depots=depots,
        teams=teams,
        config=config,
        metadata={
            "source": historical_zip_path.name,
            "snapshot_file": snapshot_filename,
            "travel_time_method": "haversine_x_road_factor_divided_by_speed",
            "cluster_count": len(customers),
            "historical_locations_used": sum(len(value) for value in grouped.values()),
            "team_count": len(teams),
            "staffing_method": "near_even_across_selected_depots",
        },
    )


def save_instance(instance: ProblemInstance, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(instance.to_dict(), file, indent=2, ensure_ascii=False)


def load_instance(path: Path) -> ProblemInstance:
    with path.open("r", encoding="utf-8") as file:
        return ProblemInstance.from_dict(json.load(file))
