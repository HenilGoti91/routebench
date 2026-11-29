"""Small-instance exact Held-Karp solver."""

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


def held_karp(route: RouteInstance, max_nodes: int = 10) -> AlgorithmResult:
    """Solve small unconstrained instances with independent subset DP."""
    started = time.perf_counter()
    stops = visit_nodes(route)
    if len(stops) > max_nodes:
        return AlgorithmResult(
            route_id=route.route_id,
            algorithm="held_karp",
            order=(),
            cost=float("inf"),
            status="unsupported_too_large",
            runtime_seconds=time.perf_counter() - started,
            metadata={"max_nodes": max_nodes},
        )

    indices = {node_id: index for index, node_id in enumerate(route.node_ids)}
    start_index = indices[route.start_node_id]
    count = len(stops)
    dp: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}

    for stop_index, node_id in enumerate(stops):
        node_index = indices[node_id]
        dp[(1 << stop_index, stop_index)] = (
            float(route.cost_matrix[start_index, node_index]),
            (stop_index,),
        )

    for mask in range(1, 1 << count):
        for last_stop in range(count):
            if not mask & (1 << last_stop):
                continue
            current = dp.get((mask, last_stop))
            if current is None:
                continue
            current_cost, path = current
            last_index = indices[stops[last_stop]]
            for next_stop in range(count):
                if mask & (1 << next_stop):
                    continue
                next_index = indices[stops[next_stop]]
                next_mask = mask | (1 << next_stop)
                candidate_cost = current_cost + float(
                    route.cost_matrix[last_index, next_index]
                )
                key = (next_mask, next_stop)
                candidate_path = (*path, next_stop)
                if key not in dp or candidate_cost < dp[key][0]:
                    dp[key] = (candidate_cost, candidate_path)

    full_mask = (1 << count) - 1
    candidates: list[tuple[float, tuple[int, ...]]] = []
    for last_stop in range(count):
        state = dp.get((full_mask, last_stop))
        if state is None:
            continue
        cost, path = state
        last_index = indices[stops[last_stop]]
        if route.route_mode == "closed":
            cost += float(route.cost_matrix[last_index, start_index])
        elif route.end_node_id is not None:
            end_index = indices[route.end_node_id]
            cost += float(route.cost_matrix[last_index, end_index])
        candidates.append((cost, path))

    if not candidates:
        if count == 0:
            order = output_order(route, ())
            total = route_cost(route, order)
            validate_result_order(route, order)
            return AlgorithmResult(
                route_id=route.route_id,
                algorithm="held_karp",
                order=order,
                cost=total,
                status="exact",
                runtime_seconds=time.perf_counter() - started,
                metadata={"optimality": "exact"},
            )
        raise RuntimeError("Held-Karp DP produced no complete route")

    _, path = min(candidates, key=lambda item: item[0])
    stop_order = tuple(stops[index] for index in path)
    order = output_order(route, stop_order)
    validate_result_order(route, order)
    total = route_cost(route, order)

    return AlgorithmResult(
        route_id=route.route_id,
        algorithm="held_karp",
        order=order,
        cost=total,
        status="exact",
        runtime_seconds=time.perf_counter() - started,
        metadata={"optimality": "exact", "method": "held-karp-dp"},
    )
