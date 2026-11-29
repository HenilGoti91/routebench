"""Amazon Last Mile dataset adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routebench.schema import RouteInstance


class UnsupportedAmazonRouteError(ValueError):
    """Raised when Amazon data semantics required by the benchmark are unverified."""


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def load_amazon_route(
    input_dir: Path,
    route_id: str,
    *,
    start_node_id: str,
    end_node_id: str | None = None,
    route_mode: str = "open",
) -> RouteInstance:
    """Load one Amazon route only after explicit route-semantics inputs are supplied."""
    input_dir = input_dir.resolve()
    routes = _load_json(input_dir / "new_route_data.json")
    travel = _load_json(input_dir / "new_travel_times.json")
    references = _load_json(input_dir / "new_actual_sequences.json")

    if route_id not in routes:
        raise KeyError(f"Unknown Amazon route_id: {route_id}")
    if route_id not in travel:
        raise KeyError(f"No travel matrix for Amazon route_id: {route_id}")

    route = routes[route_id]
    stops = route.get("stops")
    matrix = travel[route_id]
    if not isinstance(route, dict) or not isinstance(stops, dict):
        raise TypeError(f"Route {route_id} has an invalid stops section")
    if not isinstance(matrix, dict):
        raise TypeError(f"Route {route_id} has an invalid travel matrix")

    node_ids = tuple(stops.keys())
    if start_node_id not in node_ids:
        raise UnsupportedAmazonRouteError(
            f"start_node_id {start_node_id!r} is not a delivery stop in route {route_id}"
        )
    if end_node_id is not None and end_node_id not in node_ids:
        raise UnsupportedAmazonRouteError(
            f"end_node_id {end_node_id!r} is not a delivery stop in route {route_id}"
        )
    if route_mode == "closed" and end_node_id is not None:
        raise UnsupportedAmazonRouteError(
            "Closed Amazon routes must return to start_node_id; do not supply end_node_id"
        )

    if set(matrix) != set(node_ids):
        raise UnsupportedAmazonRouteError(
            f"Travel matrix nodes do not exactly match route {route_id} stop nodes"
        )
    for row_id in node_ids:
        row = matrix.get(row_id)
        if not isinstance(row, dict) or set(row) != set(node_ids):
            raise UnsupportedAmazonRouteError(
                f"Travel matrix is not square and complete for route {route_id}"
            )

    cost_matrix = np.asarray(
        [[matrix[row_id][col_id] for col_id in node_ids] for row_id in node_ids],
        dtype=np.float64,
    )

    reference_order: tuple[str, ...] | None = None
    reference_section = references.get(route_id)
    if isinstance(reference_section, dict) and isinstance(
        reference_section.get("actual"), dict
    ):
        ranks = reference_section["actual"]
        if set(ranks) == set(node_ids):
            reference_order = tuple(
                sorted(node_ids, key=lambda node_id: ranks[node_id])
            )

    return RouteInstance(
        route_id=route_id,
        node_ids=node_ids,
        start_node_id=start_node_id,
        end_node_id=end_node_id,
        cost_matrix=cost_matrix,
        cost_unit="source-reported travel time; unit unverified",
        reference_order=reference_order,
        cost_source="Amazon almrrc2021 new_travel_times.json",
        route_mode=route_mode,
    )
