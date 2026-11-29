"""Session-backed scenario editing and map-click handling."""

from __future__ import annotations

from collections.abc import MutableMapping
from copy import deepcopy
from typing import Any

from networkx import MultiDiGraph

from routebench.geography import (
    AHMEDABAD_CENTER,
    MAX_SNAP_DISTANCE_METRES,
    SNAP_WARNING_METRES,
    STUDY_RADIUS_METRES,
    haversine_metres,
    snap_point,
)

ScenarioState = MutableMapping[str, Any]


def initialize_state(state: ScenarioState) -> None:
    """Create shared scenario and result keys without overwriting user state."""
    state.setdefault("scenario_depot", None)
    state.setdefault("scenario_stops", [])
    state.setdefault("scenario_undo", [])
    state.setdefault("scenario_next_stop_number", 1)
    state.setdefault("scenario_results", None)
    state.setdefault("scenario_result_signature", None)
    state.setdefault("scenario_status", "not_run")
    state.setdefault("scenario_notice", None)
    state.setdefault("last_clicked_location", None)
    state.setdefault("last_processed_click", None)
    state.setdefault("selected_stop", None)
    state.setdefault("map_view_generation", 0)
    state.setdefault("force_map_view", True)
    state.setdefault("map_view_center", AHMEDABAD_CENTER)
    state.setdefault("map_view_zoom", 13)


def scenario_signature(state: ScenarioState) -> tuple[Any, ...]:
    """Return a stable signature for all route-defining scenario values."""
    depot = state.get("scenario_depot")
    stops = state.get("scenario_stops", [])
    return (
        depot["node_id"] if depot else None,
        tuple(stop["node_id"] for stop in stops),
    )


def results_are_current(state: ScenarioState) -> bool:
    """True when saved comparison results match the current scenario."""
    results = state.get("scenario_results")
    if not results:
        return False
    return state.get("scenario_result_signature") == scenario_signature(state)


def scenario_is_valid(state: ScenarioState, graph_loaded: bool) -> bool:
    """Check graph availability and the minimum depot/two-stop route."""
    return (
        graph_loaded
        and state.get("scenario_depot") is not None
        and len(state.get("scenario_stops", [])) >= 2
    )


def click_fingerprint(latitude: float, longitude: float) -> tuple[float, float]:
    """Identify one st_folium last_clicked event across Streamlit reruns."""
    return (round(float(latitude), 7), round(float(longitude), 7))


def parse_clicked_latlng(clicked: dict[str, Any]) -> tuple[float, float]:
    """Read lat/lng from streamlit-folium last_clicked payload."""
    if "lat" in clicked and "lng" in clicked:
        return float(clicked["lat"]), float(clicked["lng"])
    if "latitude" in clicked and "longitude" in clicked:
        return float(clicked["latitude"]), float(clicked["longitude"])
    raise KeyError("Map click payload is missing lat/lng")


def remember_processed_click(state: ScenarioState, clicked: dict[str, Any]) -> None:
    """Mark a lingering last_clicked payload as consumed without editing the scenario."""
    latitude, longitude = parse_clicked_latlng(clicked)
    state["last_clicked_location"] = {
        "latitude": latitude,
        "longitude": longitude,
    }
    state["last_processed_click"] = click_fingerprint(latitude, longitude)


def _snapshot(state: ScenarioState) -> dict[str, Any]:
    return {
        "depot": deepcopy(state.get("scenario_depot")),
        "stops": deepcopy(state.get("scenario_stops", [])),
        "next_stop_number": state.get("scenario_next_stop_number", 1),
    }


def _undo_stack(state: ScenarioState) -> list[Any]:
    undo = state.get("scenario_undo")
    if undo is None:
        undo = []
        state["scenario_undo"] = undo
    return undo


def _save_undo(state: ScenarioState) -> None:
    undo = _undo_stack(state)
    undo.append(_snapshot(state))
    del undo[:-50]


def _invalidate_results(state: ScenarioState) -> None:
    had_results = state.get("scenario_results") is not None
    state["scenario_results"] = None
    state["scenario_result_signature"] = None
    state["scenario_status"] = "stale" if had_results else "not_run"


def undo_scenario(state: ScenarioState) -> bool:
    """Restore the previous scenario snapshot and invalidate computed routes."""
    undo = _undo_stack(state)
    if not undo:
        return False
    snapshot = undo.pop()
    state["scenario_depot"] = snapshot["depot"]
    state["scenario_stops"] = snapshot["stops"]
    state["scenario_next_stop_number"] = snapshot["next_stop_number"]
    _invalidate_results(state)
    return True


def clear_stops(state: ScenarioState) -> None:
    """Remove stops but preserve the depot."""
    _save_undo(state)
    state["scenario_stops"] = []
    state["scenario_next_stop_number"] = 1
    _invalidate_results(state)


def clear_scenario(state: ScenarioState) -> None:
    """Clear depot, stops, prior click, and all computed results."""
    _save_undo(state)
    state["scenario_depot"] = None
    state["scenario_stops"] = []
    state["scenario_next_stop_number"] = 1
    state["last_clicked_location"] = None
    state["last_processed_click"] = None
    state["selected_stop"] = None
    _invalidate_results(state)


def handle_map_click(
    state: ScenarioState,
    clicked: dict[str, Any],
    placement_mode: str,
    graph: MultiDiGraph,
    *,
    map_generation: int | None = None,
) -> tuple[bool, str]:
    """Apply one returned map click exactly once to the session scenario."""
    del map_generation
    latitude, longitude = parse_clicked_latlng(clicked)
    state["last_clicked_location"] = {
        "latitude": latitude,
        "longitude": longitude,
    }
    fingerprint = click_fingerprint(latitude, longitude)
    if state.get("last_processed_click") == fingerprint:
        return False, "This map click was already processed."
    state["last_processed_click"] = fingerprint

    center_lat, center_lng = AHMEDABAD_CENTER
    study_distance = haversine_metres(
        center_lat,
        center_lng,
        latitude,
        longitude,
    )
    if study_distance > STUDY_RADIUS_METRES:
        return False, (
            "Location is outside the configured Ahmedabad study area "
            f"({STUDY_RADIUS_METRES} m radius)."
        )

    if placement_mode not in {
        "Set/replace depot",
        "Add delivery stop",
        "Remove nearest stop",
    }:
        raise ValueError(f"Unknown placement mode: {placement_mode}")

    if placement_mode == "Remove nearest stop":
        stops = state.get("scenario_stops", [])
        if not stops:
            return False, "There are no delivery stops to remove."
        nearest = min(
            stops,
            key=lambda stop: haversine_metres(
                latitude,
                longitude,
                stop["clicked_latitude"],
                stop["clicked_longitude"],
            ),
        )
        distance = haversine_metres(
            latitude,
            longitude,
            nearest["clicked_latitude"],
            nearest["clicked_longitude"],
        )
        if distance > MAX_SNAP_DISTANCE_METRES:
            return False, (
                "No delivery stop is within "
                f"{MAX_SNAP_DISTANCE_METRES} m of the clicked location."
            )
        _save_undo(state)
        stops.remove(nearest)
        _invalidate_results(state)
        return True, f"Removed {nearest['id']} ({distance:.1f} m away)."

    node_id, snapped_lat, snapped_lng, snap_distance = snap_point(
        graph,
        latitude,
        longitude,
    )
    if snap_distance > MAX_SNAP_DISTANCE_METRES:
        return False, (
            f"Nearest road is {snap_distance:.1f} m away; maximum permitted "
            f"snap distance is {MAX_SNAP_DISTANCE_METRES} m. "
            "The clicked location was not used as a snapped road point."
        )
    occupied = {
        item["node_id"]
        for item in [state.get("scenario_depot"), *state.get("scenario_stops", [])]
        if item is not None
    }
    if placement_mode == "Set/replace depot":
        depot = state.get("scenario_depot")
        if depot is not None:
            occupied.discard(depot["node_id"])
    if node_id in occupied:
        return False, (
            "This click snaps to a road node already used by the depot or a stop. "
            "Choose a different location."
        )

    _save_undo(state)
    location = {
        "node_id": node_id,
        "clicked_latitude": latitude,
        "clicked_longitude": longitude,
        "snapped_latitude": snapped_lat,
        "snapped_longitude": snapped_lng,
        "snap_distance_metres": snap_distance,
    }
    snap_note = (
        f"Clicked ({latitude:.6f}, {longitude:.6f}); "
        f"snapped to road node {node_id} at "
        f"({snapped_lat:.6f}, {snapped_lng:.6f}), {snap_distance:.1f} m away."
    )
    if snap_distance >= SNAP_WARNING_METRES:
        snap_note += (
            f" Warning: snap offset is {snap_distance:.1f} m, which is far from "
            "the clicked point but still within the allowed limit."
        )
    if placement_mode == "Set/replace depot":
        state["scenario_depot"] = {"id": "Depot", **location}
        message = f"Depot set. {snap_note}"
    else:
        number = state.get("scenario_next_stop_number", 1)
        stop = {"id": f"Stop {number}", **location}
        stops = state.get("scenario_stops")
        if stops is None:
            stops = []
            state["scenario_stops"] = stops
        stops.append(stop)
        state["scenario_stops"] = stops
        state["scenario_next_stop_number"] = number + 1
        message = f"{stop['id']} added. {snap_note}"

    _invalidate_results(state)
    return True, message
