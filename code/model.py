from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class NetworkInstance:
    """Finite-scenario network action-selection instance.

    ``base[w][e]`` is the capacity of edge ``e`` in scenario ``w`` before
    actions. ``increments[a][w][e]`` is the nonnegative additive capacity
    supplied by action ``a``.  The reported benchmark experiments use integer capacities.
    """

    name: str
    node_count: int
    source: int
    sink: int
    edges: tuple[tuple[int, int], ...]
    base: tuple[tuple[int, ...], ...]
    increments: tuple[tuple[tuple[int, ...], ...], ...]
    budget: int
    target: int
    risk_aversion: float
    tail_fraction: float
    family: str = "unspecified"
    seed: int = 0
    capacity_mode: str = "additive"

    def __post_init__(self) -> None:
        if self.node_count < 2 or self.source == self.sink:
            raise ValueError("invalid source/sink network")
        if not (0 <= self.source < self.node_count and 0 <= self.sink < self.node_count):
            raise ValueError("source/sink outside node range")
        if len(set(self.edges)) != len(self.edges):
            raise ValueError("parallel or duplicated edges are not supported")
        edge_count = len(self.edges)
        if edge_count == 0 or self.scenario_count == 0 or self.action_count == 0:
            raise ValueError("instance must contain edges, scenarios, and actions")
        if not (0 <= self.budget <= self.action_count):
            raise ValueError("invalid action budget")
        if self.target < 0 or self.risk_aversion < 0:
            raise ValueError("target and risk aversion must be nonnegative")
        if not (0 < self.tail_fraction <= 1):
            raise ValueError("tail_fraction must lie in (0,1]")
        if self.capacity_mode not in {"additive", "max_coverage"}:
            raise ValueError("capacity_mode must be additive or max_coverage")
        for u, v in self.edges:
            if not (0 <= u < self.node_count and 0 <= v < self.node_count) or u == v:
                raise ValueError("invalid directed edge")
        for row in self.base:
            if len(row) != edge_count or any(int(value) != value or value < 0 for value in row):
                raise ValueError("base capacities must be nonnegative integers")
        for action in self.increments:
            if len(action) != self.scenario_count:
                raise ValueError("action scenario dimension mismatch")
            for row in action:
                if len(row) != edge_count or any(int(value) != value or value < 0 for value in row):
                    raise ValueError("capacity increments must be nonnegative integers")

    @property
    def scenario_count(self) -> int:
        return len(self.base)

    @property
    def action_count(self) -> int:
        return len(self.increments)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def capacities(
        self,
        scenario: int,
        selected: Iterable[int] = (),
        fractional_actions: Sequence[float] | None = None,
    ) -> list[float]:
        values = [float(value) for value in self.base[scenario]]
        selected_tuple = tuple(int(action) for action in selected)
        if self.capacity_mode == "additive":
            for action in selected_tuple:
                row = self.increments[action][scenario]
                for edge_index, increment in enumerate(row):
                    values[edge_index] += float(increment)
        else:
            current_extra = [0.0] * self.edge_count
            for action in selected_tuple:
                row = self.increments[action][scenario]
                for edge_index, increment in enumerate(row):
                    current_extra[edge_index] = max(current_extra[edge_index], float(increment))
            for edge_index, increment in enumerate(current_extra):
                values[edge_index] += increment
        if fractional_actions is not None:
            if len(fractional_actions) != self.action_count:
                raise ValueError("fractional action vector has wrong length")
            current_extra = [0.0] * self.edge_count
            if self.capacity_mode == "max_coverage":
                for action in selected_tuple:
                    for edge_index, increment in enumerate(self.increments[action][scenario]):
                        current_extra[edge_index] = max(current_extra[edge_index], float(increment))
            for action, weight in enumerate(fractional_actions):
                if abs(float(weight)) <= 1e-15:
                    continue
                row = self.increments[action][scenario]
                for edge_index, increment in enumerate(row):
                    marginal = float(increment)
                    if self.capacity_mode == "max_coverage":
                        marginal = max(0.0, marginal - current_extra[edge_index])
                    values[edge_index] += float(weight) * marginal
        return values

    def marginal_capacities(
        self, scenario: int, selected: Iterable[int], action: int
    ) -> tuple[float, ...]:
        if self.capacity_mode == "additive":
            return tuple(float(value) for value in self.increments[action][scenario])
        current_extra = [0.0] * self.edge_count
        for chosen in selected:
            for edge_index, increment in enumerate(self.increments[int(chosen)][scenario]):
                current_extra[edge_index] = max(current_extra[edge_index], float(increment))
        return tuple(
            max(0.0, float(increment) - current_extra[edge_index])
            for edge_index, increment in enumerate(self.increments[action][scenario])
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "node_count": self.node_count,
            "source": self.source,
            "sink": self.sink,
            "edges": [list(edge) for edge in self.edges],
            "base": [list(row) for row in self.base],
            "increments": [[list(row) for row in action] for action in self.increments],
            "budget": self.budget,
            "target": self.target,
            "risk_aversion": self.risk_aversion,
            "tail_fraction": self.tail_fraction,
            "family": self.family,
            "seed": self.seed,
            "capacity_mode": self.capacity_mode,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "NetworkInstance":
        return cls(
            name=str(payload["name"]),
            node_count=int(payload["node_count"]),
            source=int(payload["source"]),
            sink=int(payload["sink"]),
            edges=tuple((int(u), int(v)) for u, v in payload["edges"]),
            base=tuple(tuple(int(value) for value in row) for row in payload["base"]),
            increments=tuple(
                tuple(tuple(int(value) for value in row) for row in action)
                for action in payload["increments"]
            ),
            budget=int(payload["budget"]),
            target=int(payload["target"]),
            risk_aversion=float(payload["risk_aversion"]),
            tail_fraction=float(payload["tail_fraction"]),
            family=str(payload.get("family", "unspecified")),
            seed=int(payload.get("seed", 0)),
            capacity_mode=str(payload.get("capacity_mode", "additive")),
        )
