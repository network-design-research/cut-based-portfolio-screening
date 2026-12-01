from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence


@dataclass
class _Arc:
    to: int
    reverse: int
    residual: float


def max_flow_min_cut(
    node_count: int,
    edges: Sequence[tuple[int, int]],
    capacities: Sequence[float],
    source: int,
    sink: int,
    tolerance: float = 1e-10,
) -> tuple[float, frozenset[int]]:
    """Dinic max flow with a canonical residual-reachable source-side cut."""

    if len(edges) != len(capacities):
        raise ValueError("edge/capacity length mismatch")
    graph: list[list[_Arc]] = [[] for _ in range(node_count)]

    def add_arc(u: int, v: int, capacity: float) -> None:
        if capacity < -tolerance:
            raise ValueError("negative capacity")
        forward = _Arc(v, len(graph[v]), max(0.0, float(capacity)))
        backward = _Arc(u, len(graph[u]), 0.0)
        graph[u].append(forward)
        graph[v].append(backward)

    for (u, v), capacity in zip(edges, capacities):
        add_arc(int(u), int(v), float(capacity))

    total = 0.0
    while True:
        level = [-1] * node_count
        level[source] = 0
        queue: deque[int] = deque([source])
        while queue:
            u = queue.popleft()
            for arc in graph[u]:
                if arc.residual > tolerance and level[arc.to] < 0:
                    level[arc.to] = level[u] + 1
                    queue.append(arc.to)
        if level[sink] < 0:
            break
        cursor = [0] * node_count

        def send(u: int, amount: float) -> float:
            if u == sink:
                return amount
            while cursor[u] < len(graph[u]):
                index = cursor[u]
                arc = graph[u][index]
                if arc.residual > tolerance and level[arc.to] == level[u] + 1:
                    pushed = send(arc.to, min(amount, arc.residual))
                    if pushed > tolerance:
                        arc.residual -= pushed
                        graph[arc.to][arc.reverse].residual += pushed
                        return pushed
                cursor[u] += 1
            return 0.0

        while True:
            pushed = send(source, float("inf"))
            if pushed <= tolerance:
                break
            total += pushed

    reachable = {source}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for arc in graph[u]:
            if arc.residual > tolerance and arc.to not in reachable:
                reachable.add(arc.to)
                queue.append(arc.to)
    return total, frozenset(reachable)


def cut_capacity(
    edges: Sequence[tuple[int, int]],
    capacities: Sequence[float],
    source_side: frozenset[int] | set[int],
) -> float:
    return sum(
        float(capacity)
        for (u, v), capacity in zip(edges, capacities)
        if u in source_side and v not in source_side
    )
