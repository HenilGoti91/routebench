"""Analysis and visualization helpers for saved benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import pandas as pd
import plotly.express as px


def load_benchmark_results(path: str | Path) -> pd.DataFrame:
    """Load benchmark rows from a saved JSON result file."""
    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict) or not isinstance(value.get("rows"), list):
        raise TypeError("Benchmark result root must contain a rows list")
    return pd.DataFrame(value["rows"])


def summarize_results(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize only values present in saved benchmark rows."""
    if frame.empty:
        return {"row_count": 0, "by_algorithm": {}, "paired_improvement": {}}

    by_algorithm: dict[str, Any] = {}
    for algorithm, group in frame.groupby("algorithm"):
        costs = [float(value) for value in group["route_cost"] if pd.notna(value)]
        runtimes = [
            float(value) for value in group["runtime_seconds"] if pd.notna(value)
        ]
        by_algorithm[str(algorithm)] = {
            "row_count": len(group),
            "cost_median": median(costs) if costs else None,
            "cost_min": min(costs) if costs else None,
            "cost_max": max(costs) if costs else None,
            "runtime_median_seconds": median(runtimes) if runtimes else None,
        }

    paired_improvement: dict[str, float] = {}
    if {"route_id", "repeat", "algorithm", "route_cost"}.issubset(frame.columns):
        pivots = frame.pivot_table(
            index=["route_id", "repeat"],
            columns="algorithm",
            values="route_cost",
            aggfunc="first",
        )
        if "nearest_neighbor" in pivots:
            baseline = pivots["nearest_neighbor"]
            for algorithm in pivots.columns:
                if algorithm == "nearest_neighbor":
                    continue
                differences = baseline - pivots[algorithm]
                paired_improvement[str(algorithm)] = float(differences.median())

    return {
        "row_count": len(frame),
        "dataset_versions": sorted(
            str(value) for value in frame["dataset_version"].dropna().unique()
        ),
        "by_algorithm": by_algorithm,
        "paired_improvement_over_nearest_neighbor_median": paired_improvement,
    }


def generate_result_plots(
    frame: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Write plots from saved rows, labelled with actual dataset version."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    if frame.empty:
        return generated

    cost_path = output / "route_cost_vs_stop_count.html"
    runtime_path = output / "runtime_vs_stop_count.html"

    cost_figure = px.scatter(
        frame,
        x="stop_count",
        y="route_cost",
        color="algorithm",
        symbol="dataset_version",
        hover_data=["route_id", "status", "repeat"],
        title="Route cost versus stop count",
    )
    cost_figure.write_html(cost_path)
    generated.append(cost_path)

    runtime_figure = px.scatter(
        frame,
        x="stop_count",
        y="runtime_seconds",
        color="algorithm",
        symbol="dataset_version",
        hover_data=["route_id", "status", "repeat"],
        title="Algorithm runtime versus stop count",
    )
    runtime_figure.write_html(runtime_path)
    generated.append(runtime_path)
    return generated
