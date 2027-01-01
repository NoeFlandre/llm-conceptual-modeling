from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from llm_conceptual_modeling.common.types import Edge


def _nodes_from_edges(edges: Iterable[Edge]) -> set[str]:
    nodes: set[str] = set()
    for start, end in edges:
        nodes.add(start)
        nodes.add(end)
    return nodes


def _sorted_edge(left: str, right: str) -> Edge:
    return (left, right) if left <= right else (right, left)


def _edges_from_graph(graph: Any) -> list[Edge]:
    if hasattr(graph, "edges"):
        edges_attr = graph.edges
        edges = edges_attr() if callable(edges_attr) else edges_attr
        return [(str(start), str(end)) for start, end in edges]

    return [(str(start), str(end)) for start, end in graph]


def _build_undirected_adjacency(edges: Iterable[Edge]) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for start, end in edges:
        adjacency[start].add(end)
        adjacency[end].add(start)
    return adjacency


def _connected_component_ids(adjacency: dict[str, set[str]]) -> dict[str, int]:
    component_ids: dict[str, int] = {}
    for component_id, root in enumerate(adjacency):
        if root in component_ids:
            continue
        component_ids[root] = component_id
        pending = [root]
        while pending:
            for neighbor in adjacency[pending.pop()]:
                if neighbor not in component_ids:
                    component_ids[neighbor] = component_id
                    pending.append(neighbor)
    return component_ids


def find_valid_connections(
    graph: Any,
    subgraph1: list[Edge],
    subgraph2: list[Edge],
) -> set[tuple[str, str]]:
    """Return the cross-subgraph node pairs joined by some path in the undirected graph."""
    nodes1 = _nodes_from_edges(subgraph1)
    nodes2 = _nodes_from_edges(subgraph2)
    component_ids = _connected_component_ids(
        _build_undirected_adjacency(_edges_from_graph(graph))
    )
    return {
        _sorted_edge(left, right)
        for left in nodes1
        if left in component_ids
        for right in nodes2
        if left != right and component_ids.get(right) == component_ids[left]
    }
