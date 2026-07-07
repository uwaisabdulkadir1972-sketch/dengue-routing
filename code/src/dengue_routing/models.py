"""Core data structures shared by every solver and heuristic.

Keeping one representation prevents the exact solver, greedy methods, local
search, and simulated annealing from accidentally solving different problems.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Node:
    node_id: str
    name: str
    kind: str
    latitude: float
    longitude: float
    service_minutes: float = 0.0
    earliest_minutes: float = 0.0
    latest_minutes: float = 0.0
    priority: str | None = None
    case_size: int | None = None


@dataclass(frozen=True)
class Team:
    team_id: str
    depot_id: str


@dataclass(frozen=True)
class ProblemInstance:
    name: str
    nodes: tuple[Node, ...]
    customer_ids: tuple[str, ...]
    teams: tuple[Team, ...]
    travel_minutes: tuple[tuple[float, ...], ...]
    shift_minutes: float
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        node_ids = [node.node_id for node in self.nodes]
        team_ids = [team.team_id for team in self.teams]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("Node IDs must be unique")
        if len(team_ids) != len(set(team_ids)):
            raise ValueError("Team IDs must be unique")
        if len(self.travel_minutes) != len(self.nodes):
            raise ValueError("Travel matrix row count must match node count")
        if any(len(row) != len(self.nodes) for row in self.travel_minutes):
            raise ValueError("Travel matrix must be square")
        known = set(node_ids)
        if not set(self.customer_ids).issubset(known):
            raise ValueError("Every customer ID must refer to a node")
        if any(team.depot_id not in known for team in self.teams):
            raise ValueError("Every team depot must refer to a node")
        object.__setattr__(
            self, "_node_by_id_cache", {node.node_id: node for node in self.nodes}
        )
        object.__setattr__(
            self, "_team_by_id_cache", {team.team_id: team for team in self.teams}
        )
        object.__setattr__(
            self,
            "_node_index_cache",
            {node_id: index for index, node_id in enumerate(node_ids)},
        )

    @property
    def node_by_id(self) -> dict[str, Node]:
        return dict(self._node_by_id_cache)

    @property
    def team_by_id(self) -> dict[str, Team]:
        return dict(self._team_by_id_cache)

    @property
    def node_index(self) -> dict[str, int]:
        return dict(self._node_index_cache)

    def travel(self, origin_id: str, destination_id: str) -> float:
        index = self._node_index_cache
        return self.travel_minutes[index[origin_id]][index[destination_id]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "nodes": [asdict(node) for node in self.nodes],
            "customer_ids": list(self.customer_ids),
            "teams": [asdict(team) for team in self.teams],
            "travel_minutes": [list(row) for row in self.travel_minutes],
            "shift_minutes": self.shift_minutes,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProblemInstance":
        return cls(
            name=data["name"],
            nodes=tuple(Node(**node) for node in data["nodes"]),
            customer_ids=tuple(data["customer_ids"]),
            teams=tuple(Team(**team) for team in data["teams"]),
            travel_minutes=tuple(tuple(row) for row in data["travel_minutes"]),
            shift_minutes=float(data["shift_minutes"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class RouteSchedule:
    team_id: str
    stops: tuple[str, ...]
    service_starts: tuple[float, ...]
    return_minutes: float
    travel_minutes: float
    waiting_minutes: float
    total_lateness_minutes: float
    shift_overtime_minutes: float
    feasible: bool
    violations: tuple[str, ...]


@dataclass(frozen=True)
class SolutionEvaluation:
    routes: tuple[RouteSchedule, ...]
    total_travel_minutes: float
    total_lateness_minutes: float
    total_overtime_minutes: float
    feasible: bool
    violations: tuple[str, ...]

    def penalized_cost(self, penalty_per_minute: float = 1_000.0) -> float:
        """Cost used when a metaheuristic temporarily explores infeasibility."""

        structural_penalty = 100_000.0 * len(self.violations)
        time_penalty = penalty_per_minute * (
            self.total_lateness_minutes + self.total_overtime_minutes
        )
        return self.total_travel_minutes + time_penalty + structural_penalty
