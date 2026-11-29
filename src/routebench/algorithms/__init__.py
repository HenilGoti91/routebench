"""RouteBench algorithm implementations."""

from __future__ import annotations

from itertools import pairwise

from routebench.schema import RouteInstance


def visit_nodes(route: RouteInstance) -> tuple[str, ...]:
    """Return nodes that must appear exactly once, excluding route endpoints."""
    excluded = {route.start_node_id}
    if route.end_node_id is not None:
        excluded.add(route.end_node_id)
    return tuple(node_id for node_id in route.node_ids if node_id not in excluded)


def output_order(route: RouteInstance, stops: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Build an explicit route order from a stop sequence."""
    order = [route.start_node_id, *stops]
    if route.end_node_id is not None:
        order.append(route.end_node_id)
    elif route.route_mode == "closed":
        order.append(route.start_node_id)
    return tuple(order)


def route_cost(route: RouteInstance, order: tuple[str, ...]) -> float:
    """Evaluate an order using the original source cost matrix."""
    indices = {node_id: index for index, node_id in enumerate(route.node_ids)}
    total = 0.0
    for origin, destination in pairwise(order):
        if origin not in indices or destination not in indices:
            raise ValueError("Route order contains a node outside node_ids")
        total += float(route.cost_matrix[indices[origin], indices[destination]])
    return total


def validate_result_order(
    route: RouteInstance,
    order: tuple[str, ...],
) -> None:
    """Validate start/end and every required stop."""
    if not order or order[0] != route.start_node_id:
        raise ValueError("Route does not begin at start_node_id")

    required = set(visit_nodes(route))
    stops = list(order[1:])
    if route.end_node_id is not None:
        if not stops or stops[-1] != route.end_node_id:
            raise ValueError("Route does not end at end_node_id")
        stops = stops[:-1]
    elif route.route_mode == "closed":
        if not stops or stops[-1] != route.start_node_id:
            raise ValueError("Closed route does not return to start_node_id")
        stops = stops[:-1]

    if len(stops) != len(set(stops)):
        raise ValueError("Route visits a stop more than once")
    if set(stops) != required:
        raise ValueError("Route does not contain every required stop exactly once")
