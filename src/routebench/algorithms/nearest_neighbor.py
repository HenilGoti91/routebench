"""Nearest-neighbour route construction."""

from __future__ import annotations

import time

from routebench.algorithms import (
    output_order,
    route_cost,
    validate_result_order,
    visit_nodes,
)
from routebench.metrics import AlgorithmResult
from routebench.schema import RouteInstance


def nearest_neighbor(route: RouteInstance) -> AlgorithmResult:
    """Construct a deterministic nearest-neighbour route."""
    started = time.perf_counter()
    remaining = list(visit_nodes(route))
    current = route.start_node_id
    indices = {node_id: index for index, node_id in enumerate(route.node_ids)}
    stops: list[str] = []

    while remaining:
        nearest = min(
            remaining,
            key=lambda node_id: (
                float(route.cost_matrix[indices[current], indices[node_id]]),
                route.node_ids.index(node_id),
            ),
        )
        stops.append(nearest)
        remaining.remove(nearest)
        current = nearest

    order = output_order(route, stops)
    validate_result_order(route, order)
    return AlgorithmResult(
        route_id=route.route_id,
        algorithm="nearest_neighbor",
        order=order,
        cost=route_cost(route, order),
        status="feasible",
        runtime_seconds=time.perf_counter() - started,
    )
