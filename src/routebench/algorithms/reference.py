"""Reference route evaluation."""

from __future__ import annotations

import time

from routebench.algorithms import route_cost, validate_result_order
from routebench.metrics import AlgorithmResult
from routebench.schema import RouteInstance


def evaluate_reference(route: RouteInstance) -> AlgorithmResult:
    """Evaluate a supplied reference route without treating it as optimal."""
    started = time.perf_counter()
    if route.reference_order is None:
        return AlgorithmResult(
            route_id=route.route_id,
            algorithm="reference",
            order=(),
            cost=float("inf"),
            status="unavailable",
            runtime_seconds=time.perf_counter() - started,
        )

    stops = tuple(
        node_id for node_id in route.reference_order
        if node_id != route.start_node_id and node_id != route.end_node_id
    )
    order = (route.start_node_id, *stops)
    if route.end_node_id is not None:
        order = (*order, route.end_node_id)
    elif route.route_mode == "closed":
        order = (*order, route.start_node_id)
    try:
        validate_result_order(route, order)
        cost = route_cost(route, order)
        status = "feasible"
    except ValueError:
        cost = float("inf")
        status = "invalid"
    return AlgorithmResult(
        route_id=route.route_id,
        algorithm="reference",
        order=order,
        cost=cost,
        status=status,
        runtime_seconds=time.perf_counter() - started,
    )
