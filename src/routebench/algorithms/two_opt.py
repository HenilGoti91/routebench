"""Directed-cost 2-opt improvement."""

from __future__ import annotations

import time

from routebench.algorithms import route_cost, validate_result_order
from routebench.algorithms.nearest_neighbor import nearest_neighbor
from routebench.metrics import AlgorithmResult
from routebench.schema import RouteInstance


def two_opt(route: RouteInstance) -> AlgorithmResult:
    """Improve a nearest-neighbour route with directed-cost 2-opt reversals."""
    started = time.perf_counter()
    initial = nearest_neighbor(route)
    order = list(initial.order)

    def stop_bounds() -> tuple[int, int]:
        end_exclusive = len(order)
        if route.end_node_id is not None or route.route_mode == "closed":
            end_exclusive -= 1
        return 1, end_exclusive

    best = tuple(order)
    best_cost = route_cost(route, best)
    improved = True
    while improved:
        improved = False
        lower, upper = stop_bounds()
        for i in range(lower, upper):
            for j in range(i + 1, upper + 1):
                candidate = tuple(order[:i] + list(reversed(order[i:j])) + order[j:])
                candidate_cost = route_cost(route, candidate)
                if candidate_cost < best_cost:
                    best = candidate
                    best_cost = candidate_cost
                    order = list(candidate)
                    improved = True
                    break
            if improved:
                break

    validate_result_order(route, best)
    return AlgorithmResult(
        route_id=route.route_id,
        algorithm="two_opt",
        order=best,
        cost=best_cost,
        status="feasible",
        runtime_seconds=time.perf_counter() - started,
        metadata={"initial_algorithm": "nearest_neighbor"},
    )
