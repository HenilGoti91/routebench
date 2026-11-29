"""OR-Tools routing model integration."""

from __future__ import annotations

import time

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from routebench.algorithms import (
    route_cost,
    validate_result_order,
    visit_nodes,
)
from routebench.metrics import AlgorithmResult
from routebench.schema import RouteInstance


def ortools_route(
    route: RouteInstance,
    *,
    time_limit_seconds: float = 10.0,
    cost_scale: int = 1_000_000,
    seed: int = 0,
) -> AlgorithmResult:
    """Solve with OR-Tools while preserving original costs for reporting."""
    started = time.perf_counter()
    stops = visit_nodes(route)

    solver_nodes = (route.start_node_id, *stops)
    if route.end_node_id is not None and route.end_node_id not in solver_nodes:
        solver_nodes = (*solver_nodes, route.end_node_id)

    size = len(solver_nodes)
    indices = {node_id: index for index, node_id in enumerate(solver_nodes)}
    if route.route_mode == "open" and route.end_node_id is None:
        return AlgorithmResult(
            route_id=route.route_id,
            algorithm="ortools",
            order=(),
            cost=float("inf"),
            status="unsupported_open_route",
            runtime_seconds=time.perf_counter() - started,
            metadata={
                "time_limit_seconds": time_limit_seconds,
                "cost_scale": cost_scale,
                "seed": seed,
                "limitation": "OR-Tools requires an explicit start or end depot",
            },
        )

    start_index = indices[route.start_node_id]
    end_index = (
        indices[route.end_node_id]
        if route.end_node_id is not None
        else start_index
    )
    manager = pywrapcp.RoutingIndexManager(
        size,
        1,
        [start_index],
        [end_index],
    )
    routing = pywrapcp.RoutingModel(manager)

    def cost_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        source_from = solver_nodes[from_node]
        source_to = solver_nodes[to_node]
        source_from_index = route.node_ids.index(source_from)
        source_to_index = route.node_ids.index(source_to)
        original = float(route.cost_matrix[source_from_index, source_to_index])
        return max(0, round(original * cost_scale))

    callback_index = routing.RegisterTransitCallback(cost_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(callback_index)
    search = pywrapcp.DefaultRoutingSearchParameters()
    search.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search.time_limit.seconds = max(1, int(time_limit_seconds))

    assignment = routing.SolveWithParameters(search)
    if assignment is None:
        return AlgorithmResult(
            route_id=route.route_id,
            algorithm="ortools",
            order=(),
            cost=float("inf"),
            status="no_solution",
            runtime_seconds=time.perf_counter() - started,
            metadata={
                "time_limit_seconds": time_limit_seconds,
                "cost_scale": cost_scale,
                "seed": seed,
            },
        )

    index = routing.Start(0)
    solved_nodes: list[str] = []
    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        solved_nodes.append(solver_nodes[node])
        index = assignment.Value(routing.NextVar(index))
    end_node = manager.IndexToNode(index)
    solved_nodes.append(solver_nodes[end_node])
    order = tuple(solved_nodes)

    try:
        validate_result_order(route, order)
        status = "feasible"
        cost = route_cost(route, order)
    except ValueError:
        status = "invalid"
        cost = float("inf")

    return AlgorithmResult(
        route_id=route.route_id,
        algorithm="ortools",
        order=order,
        cost=cost,
        status=status,
        runtime_seconds=time.perf_counter() - started,
        metadata={
            "time_limit_seconds": time_limit_seconds,
            "cost_scale": cost_scale,
            "seed": seed,
        },
    )
