"""Amazon dataset audit implementation."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from pathlib import Path
from statistics import median
from typing import Any

SOURCE_URL = "https://registry.opendata.aws/amazon-last-mile-challenges/"
S3_PREFIX = "s3://amazon-last-mile-challenges/almrrc2021/"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def audit_amazon_directory(input_dir: Path) -> dict[str, Any]:
    """Audit a directory containing downloaded Amazon data sample files."""
    input_dir = input_dir.resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Audit input is not a directory: {input_dir}")

    route_path = input_dir / "new_route_data.json"
    package_path = input_dir / "new_package_data.json"
    travel_path = input_dir / "new_travel_times.json"
    reference_path = input_dir / "new_actual_sequences.json"

    required = [route_path, package_path, travel_path, reference_path]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required audit sample files: " + ", ".join(missing)
        )

    routes = _load_json(route_path)
    packages = _load_json(package_path)
    travel = _load_json(travel_path)
    references = _load_json(reference_path)

    stop_counts: list[int] = []
    route_field_presence: dict[str, int] = {
        "station_code": 0,
        "departure_time_utc": 0,
        "executor_capacity_cm3": 0,
        "stops": 0,
    }
    station_counts: list[int] = []
    route_keys: set[str] = set()
    stop_keys: set[str] = set()
    for route in routes.values():
        if not isinstance(route, dict):
            continue
        route_keys.update(route.keys())
        for field in route_field_presence:
            if field in route and route[field] is not None:
                route_field_presence[field] += 1
        stops = route.get("stops", {})
        if isinstance(stops, dict):
            stop_counts.append(len(stops))
            station_counts.append(
                sum(
                    isinstance(stop, dict) and stop.get("type") == "Station"
                    for stop in stops.values()
                )
            )
            for stop in stops.values():
                if isinstance(stop, dict):
                    stop_keys.update(stop.keys())

    package_fields: set[str] = set()
    package_field_present = {
        "time_window": 0,
        "planned_service_time_seconds": 0,
        "dimensions": 0,
    }
    package_count = 0
    for route_packages in packages.values():
        if not isinstance(route_packages, dict):
            continue
        for stop_packages in route_packages.values():
            if not isinstance(stop_packages, dict):
                continue
            for package in stop_packages.values():
                package_count += 1
                if not isinstance(package, dict):
                    continue
                package_fields.update(package.keys())
                for field in package_field_present:
                    if field in package:
                        package_field_present[field] += 1

    matrix_checks: list[dict[str, Any]] = []
    for route_id, matrix in travel.items():
        if not isinstance(matrix, dict):
            matrix_checks.append({"route_id": route_id, "valid": False})
            continue
        size = len(matrix)
        square = all(isinstance(row, dict) and len(row) == size for row in matrix.values())
        finite = True
        asymmetric_edges = 0
        all_keys = set(matrix)
        for row_id, row in matrix.items():
            if not isinstance(row, dict) or set(row) != all_keys:
                square = False
                continue
            for col_id, value in row.items():
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    finite = False
                reverse = matrix.get(col_id, {}).get(row_id)
                if (
                    isinstance(value, (int, float))
                    and isinstance(reverse, (int, float))
                    and value != reverse
                ):
                    asymmetric_edges += 1
        matrix_checks.append(
            {
                "route_id": route_id,
                "size": size,
                "square": square,
                "finite": finite,
                "asymmetric_edge_count": asymmetric_edges // 2,
            }
        )

    file_report = []
    for path in sorted(input_dir.iterdir()):
        if path.is_file():
            file_report.append(
                {
                    "name": path.name,
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )

    return {
        "status": "sample_audited",
        "source": {
            "url": SOURCE_URL,
            "s3_prefix": S3_PREFIX,
            "dataset_version": "almrrc2021",
            "download_date": date.today().isoformat(),
            "license": "CC BY-NC 4.0",
        },
        "files": file_report,
        "route_and_stop_counts": {
            "route_count": len(routes),
            "stop_count_min": min(stop_counts) if stop_counts else None,
            "stop_count_median": median(stop_counts) if stop_counts else None,
            "stop_count_max": max(stop_counts) if stop_counts else None,
        },
        "missing_value_rates": {
            "route_fields": {
                field: 1.0 - (present / len(routes) if routes else 0.0)
                for field, present in route_field_presence.items()
            },
            "package_fields": {
                field: 1.0 - (present / package_count if package_count else 0.0)
                for field, present in package_field_present.items()
            },
        },
        "schema": {
            "route_fields": sorted(route_keys),
            "stop_fields": sorted(stop_keys),
            "package_fields": sorted(package_fields),
        },
        "reference_sequences": {
            "available": bool(references),
            "route_count": len(references),
            "format": "stop-id to 1-based rank",
        },
        "travel_cost_matrices": {
            "route_count": len(travel),
            "unit": "unverified",
            "matrix_checks": matrix_checks,
        },
        "coordinates": {
            "present": "lat" in stop_keys and "lng" in stop_keys,
            "mapping_validity": "unverified; dataset coordinates must not be assumed mappable",
        },
        "constraints": {
            "executor_capacity_cm3": "present",
            "package_time_windows": "present",
            "planned_service_time_seconds": "present",
            "package_dimensions": "present",
            "first_version_support": "not implemented",
        },
        "start_end_semantics": {
            "station_stop_present": bool(station_counts),
            "station_count_per_route": sorted(set(station_counts)),
            "start_location": "unverified",
            "end_location": "unverified",
            "open_or_closed": "unverified",
        },
        "limitations": [
            "Audit covers only the small new_* training sample, not the complete dataset.",
            "Travel-cost unit and start/end semantics were not verified from a complete source document.",
            "Coordinates are present but anonymized; mapping suitability is unverified.",
            "Reference sequences are ranks, not proof of optimality.",
            "Hard constraints are present and are not implemented in the first unconstrained model.",
        ],
    }
