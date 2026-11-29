"""Scaffold tests for the local toy fixture."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from routebench.algorithms.held_karp import held_karp
from routebench.algorithms.nearest_neighbor import nearest_neighbor
from routebench.algorithms.ortools_route import ortools_route
from routebench.algorithms.reference import evaluate_reference
from routebench.algorithms.two_opt import two_opt
from routebench.analysis import generate_result_plots, summarize_results
from routebench.benchmark import load_toy_route, run_benchmark
from routebench.data.amazon_adapter import load_amazon_route
from routebench.data.audit import audit_amazon_directory
from routebench.schema import RouteInstance

FIXTURE = Path(__file__).parent / "fixtures" / "toy_route.json"


def test_toy_fixture_is_valid_json_and_has_four_nodes() -> None:
    with FIXTURE.open("r", encoding="utf-8") as stream:
        fixture = json.load(stream)

    assert fixture["route_id"] == "toy-four-node"
    assert fixture["node_ids"] == ["0", "1", "2", "3"]
    assert fixture["cost_matrix"] == [
        [0, 1, 2, 10],
        [1, 0, 1, 2],
        [2, 1, 0, 1],
        [10, 2, 1, 0],
    ]


def test_amazon_sample_audit_is_measured() -> None:
    data_dir = Path(__file__).parents[1] / "data" / "raw" / "amazon"
    if not data_dir.is_dir():
        return

    report = audit_amazon_directory(data_dir)
    assert report["status"] == "sample_audited"
    assert report["route_and_stop_counts"]["route_count"] == 13


def test_amazon_adapter_loads_explicitly_parameterized_route() -> None:
    data_dir = Path(__file__).parents[1] / "data" / "raw" / "amazon"
    if not data_dir.is_dir():
        return

    route_id = "RouteID_15baae2d-bf07-4967-956a-173d4036613f"
    route = load_amazon_route(
        data_dir,
        route_id,
        start_node_id="EF",
        route_mode="open",
    )

    assert route.route_id == route_id
    assert route.start_node_id == "EF"
    assert route.cost_matrix.shape == (len(route.node_ids), len(route.node_ids))
    assert route.reference_order is not None


def test_route_instance_validates_closed_toy_route() -> None:
    route = RouteInstance(
    route_id="toy-four-node",
    node_ids=("0", "1", "2", "3"),
    start_node_id="0",
    end_node_id=None,
    cost_matrix=np.array(
        [[0, 1, 2, 10], [1, 0, 1, 2], [2, 1, 0, 1], [10, 2, 1, 0]],
        dtype=np.float64,
    ),
    cost_unit="toy units",
    route_mode="closed",
    )

    assert route.cost_matrix.shape == (4, 4)
    assert np.isfinite(route.cost_matrix).all()


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (np.array([[0, -1], [1, 0]]), "negative costs"),
        (np.array([[0, np.inf], [1, 0]]), "missing or infinite"),
        (np.array([[0, 1]], dtype=np.float64), "shape"),
    ],
)
def test_route_instance_rejects_invalid_cost_matrices(
    matrix: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        RouteInstance(
            route_id="invalid",
            node_ids=("0", "1"),
            start_node_id="0",
            end_node_id=None,
            cost_matrix=matrix,
            cost_unit="toy units",
            route_mode="open",
        )


def test_toy_algorithms_match_expected_qualities() -> None:
    route = RouteInstance(
        route_id="toy-four-node",
        node_ids=("0", "1", "2", "3"),
        start_node_id="0",
        end_node_id=None,
        cost_matrix=np.array(
            [[0, 1, 2, 10], [1, 0, 1, 2], [2, 1, 0, 1], [10, 2, 1, 0]],
            dtype=np.float64,
        ),
        cost_unit="toy units",
        cost_source="hand-checkable fixture",
        route_mode="closed",
    )

    nearest = nearest_neighbor(route)
    improved = two_opt(route)
    exact = held_karp(route)

    assert nearest.order == ("0", "1", "2", "3", "0")
    assert nearest.cost == 13
    assert improved.cost <= 6
    assert exact.status == "exact"
    assert exact.cost == 6


def test_or_tools_toy_route_is_feasible() -> None:
    route = RouteInstance(
        route_id="toy-four-node",
        node_ids=("0", "1", "2", "3"),
        start_node_id="0",
        end_node_id=None,
        cost_matrix=np.array(
            [[0, 1, 2, 10], [1, 0, 1, 2], [2, 1, 0, 1], [10, 2, 1, 0]],
            dtype=np.float64,
        ),
        cost_unit="toy units",
        route_mode="closed",
    )

    result = ortools_route(route, time_limit_seconds=1, cost_scale=1)

    assert result.status == "feasible"
    assert set(result.order[1:-1]) == {"1", "2", "3"}
    assert result.order[0] == "0"
    assert result.order[-1] == "0"


def test_reference_route_is_evaluated_as_reference_not_optimum() -> None:
    route = RouteInstance(
        route_id="toy-reference",
        node_ids=("0", "1", "2"),
        start_node_id="0",
        end_node_id=None,
        cost_matrix=np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=np.float64),
        cost_unit="toy units",
        reference_order=("1", "2"),
        route_mode="closed",
    )

    result = evaluate_reference(route)

    assert result.status == "feasible"
    assert result.order == ("0", "1", "2", "0")


def test_toy_benchmark_runner_writes_repeated_rows() -> None:
    project_dir = Path(__file__).parents[1]
    config_path = project_dir / "configs" / "smoke.yaml"

    report = run_benchmark(config_path)

    assert len(report["rows"]) == 2
    assert {row["algorithm"] for row in report["rows"]} == {
        "nearest_neighbor",
        "two_opt",
    }
    nearest = next(
        row for row in report["rows"] if row["algorithm"] == "nearest_neighbor"
    )
    assert nearest["route_cost"] == 13
    assert nearest["status"] == "feasible"


def test_load_toy_route_preserves_fixed_end() -> None:
    project_dir = Path(__file__).parents[1]
    route = load_toy_route(project_dir / "tests" / "fixtures" / "toy_route.json")

    assert route.start_node_id == "0"
    assert route.end_node_id == "0"
    assert route.route_mode == "open"


def test_saved_result_summary_and_plots(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        [
            {
                "dataset_version": "local_toy",
                "route_id": "toy",
                "repeat": 0,
                "stop_count": 4,
                "algorithm": "nearest_neighbor",
                "route_cost": 13.0,
                "runtime_seconds": 0.01,
                "status": "feasible",
            },
            {
                "dataset_version": "local_toy",
                "route_id": "toy",
                "repeat": 0,
                "stop_count": 4,
                "algorithm": "two_opt",
                "route_cost": 6.0,
                "runtime_seconds": 0.02,
                "status": "feasible",
            },
        ]
    )

    summary = summarize_results(frame)
    plots = generate_result_plots(frame, tmp_path)

    assert summary["by_algorithm"]["nearest_neighbor"]["cost_median"] == 13.0
    assert summary["paired_improvement_over_nearest_neighbor_median"]["two_opt"] == 7.0
    assert len(plots) == 2
    assert all(plot.is_file() for plot in plots)


def test_ahmedabad_cache_is_real_and_finite_when_available() -> None:
    project_dir = Path(__file__).parents[1]
    cache_path = project_dir / "data" / "cache" / "ahmedabad_drive.graphml"
    if not cache_path.is_file():
        return

    from routebench.geography import (
        load_ahmedabad_graph,
        shortest_distance_matrix,
        snap_random_points,
    )

    graph = load_ahmedabad_graph(cache_path)
    depot, stops = snap_random_points(graph, stop_count=3, seed=42)
    matrix, legs = shortest_distance_matrix(graph, [depot, *stops])

    assert len(graph.nodes) > 100
    assert len(graph.edges) > len(graph.nodes)
    assert np.asarray(matrix).shape == (4, 4)
    assert np.isfinite(matrix).all()
    assert all(legs[index][index] == [] for index in range(4))
