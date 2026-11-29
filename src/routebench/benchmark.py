"""Benchmark runner."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from routebench.algorithms.held_karp import held_karp
from routebench.algorithms.nearest_neighbor import nearest_neighbor
from routebench.algorithms.ortools_route import ortools_route
from routebench.algorithms.reference import evaluate_reference
from routebench.algorithms.two_opt import two_opt
from routebench.config import load_config
from routebench.schema import RouteInstance


def load_toy_route(path: str | Path) -> RouteInstance:
    """Load a local JSON route fixture."""
    fixture_path = Path(path)
    with fixture_path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)

    node_ids = tuple(value["node_ids"])
    end_node_id = value.get("end_node_id")
    route_mode = "closed" if end_node_id is None else "open"
    if end_node_id is not None and end_node_id == value["start_node_id"]:
        route_mode = "open"
    return RouteInstance(
        route_id=value["route_id"],
        node_ids=node_ids,
        start_node_id=value["start_node_id"],
        end_node_id=end_node_id,
        cost_matrix=np.asarray(value["cost_matrix"], dtype=np.float64),
        cost_unit=value["cost_unit"],
        cost_source=value.get("cost_source", "local fixture"),
        route_mode=route_mode,
    )


def run_benchmark(config_path: str | Path) -> dict[str, Any]:
    """Run configured algorithms and return machine-readable benchmark rows."""
    config = load_config(config_path)
    dataset = config["dataset"]
    if dataset["type"] != "local_toy":
        raise NotImplementedError(
            "The benchmark runner currently supports only local_toy datasets."
        )

    repeats = int(config.get("repeats", 1))
    seed = int(config.get("seed", 0))
    cost_scale = int(config.get("cost_scale", 1))
    route = load_toy_route(dataset["path"])
    rows: list[dict[str, Any]] = []

    for repeat in range(repeats):
        for algorithm_name in config["algorithms"]:
            if algorithm_name == "nearest_neighbor":
                result = nearest_neighbor(route)
            elif algorithm_name == "two_opt":
                result = two_opt(route)
            elif algorithm_name == "ortools":
                result = ortools_route(
                    route,
                    time_limit_seconds=10.0,
                    cost_scale=cost_scale,
                    seed=seed,
                )
            elif algorithm_name == "reference":
                result = evaluate_reference(route)
            elif algorithm_name == "held_karp":
                result = held_karp(route)
            else:
                raise ValueError(f"Unknown benchmark algorithm: {algorithm_name}")

            rows.append(
                {
                    "dataset_version": "local_toy",
                    "route_id": route.route_id,
                    "stop_count": len(route.node_ids),
                    "cost_source": route.cost_source,
                    "cost_unit": route.cost_unit,
                    "algorithm": result.algorithm,
                    "configuration": result.metadata,
                    "status": result.status,
                    "route_cost": result.cost,
                    "runtime_seconds": result.runtime_seconds,
                    "repeat": repeat,
                    "seed": seed,
                    "python_version": sys.version.split()[0],
                    "platform": platform.platform(),
                    "order": list(result.order),
                }
            )
    return {"config": str(config_path), "rows": rows}
