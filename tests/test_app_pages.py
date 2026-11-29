from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from routebench.geography import load_ahmedabad_graph, snap_point
from routebench.ui.scenario_state import (
    handle_map_click,
    scenario_is_valid,
    scenario_signature,
)

GRAPH_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "ahmedabad_drive.graphml"

APP = Path(__file__).resolve().parents[1] / "src" / "routebench" / "ui" / "app.py"
PAGES = [
    "Build a Route",
    "Compare Algorithms",
    "Experiments",
    "How It Works",
    "Data & Assumptions",
]


def _app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=180)


def _road_graph():
    return load_ahmedabad_graph(GRAPH_CACHE)


def _place_valid_scenario(at: AppTest) -> None:
    road = _road_graph()
    placements = [
        (23.0225, 72.5714, "Set/replace depot"),
        (23.0260, 72.5750, "Add delivery stop"),
        (23.0280, 72.5680, "Add delivery stop"),
    ]
    for latitude, longitude, mode in placements:
        changed, message = handle_map_click(
            at.session_state,
            {"lat": latitude, "lng": longitude},
            mode,
            road,
        )
        assert changed, message
        node_id, snapped_lat, snapped_lng, offset = snap_point(
            road, latitude, longitude
        )
        placed = (
            at.session_state["scenario_depot"]
            if mode.startswith("Set")
            else at.session_state["scenario_stops"][-1]
        )
        assert placed["node_id"] == node_id
        assert placed["snapped_latitude"] == snapped_lat
        assert placed["snapped_longitude"] == snapped_lng
        assert placed["clicked_latitude"] == latitude
        assert placed["clicked_longitude"] == longitude
        assert placed["snap_distance_metres"] == offset
        assert "Clicked" in message
        assert "snapped to road node" in message


def test_every_sidebar_page_opens() -> None:
    at = _app().run()
    assert not at.exception
    titles = {item.value for item in at.title}
    assert "Build a Route" in titles
    assert at.sidebar.radio[0].options == PAGES
    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
        assert not at.error
        assert page in {item.value for item in at.title}


def test_scenario_survives_page_changes_and_unrelated_widgets() -> None:
    at = _app().run()
    _place_valid_scenario(at)
    depot_id = at.session_state["scenario_depot"]["id"]
    stop_ids = [stop["id"] for stop in at.session_state["scenario_stops"]]
    at.sidebar.radio[0].set_value("Compare Algorithms").run()
    assert at.session_state["scenario_depot"]["id"] == depot_id
    assert [stop["id"] for stop in at.session_state["scenario_stops"]] == stop_ids
    at.sidebar.radio[0].set_value("How It Works").run()
    at.sidebar.radio[0].set_value("Build a Route").run()
    assert at.session_state["scenario_depot"]["id"] == depot_id
    assert [stop["id"] for stop in at.session_state["scenario_stops"]] == stop_ids
    at.toggle[0].set_value(False).run()
    assert at.session_state["scenario_depot"]["id"] == depot_id
    assert len(at.session_state["scenario_stops"]) == 2


def test_valid_scenario_run_comparison_then_edit_invalidates() -> None:
    at = _app().run()
    _place_valid_scenario(at)
    assert scenario_is_valid(at.session_state, graph_loaded=True)
    at.sidebar.radio[0].set_value("Compare Algorithms").run()
    assert any("Not run yet." in str(item.value) for item in at.info)
    run = next(button for button in at.button if button.label == "Run comparison")
    run.click().run(timeout=180)
    assert not at.exception
    assert not at.error
    assert at.session_state["scenario_status"] == "complete"
    rows = at.session_state["scenario_results"]["rows"]
    assert {row["algorithm"] for row in rows} == {
        "Nearest neighbour",
        "Nearest neighbour + 2-opt",
        "OR-Tools RoutingModel",
    }
    for row in rows:
        assert row["status"] == "feasible"
        assert row["route_distance_metres"] > 0
        assert row["optimization_runtime_seconds"] >= 0
    signature = scenario_signature(at.session_state)

    at.sidebar.radio[0].set_value("Build a Route").run()
    changed, _ = handle_map_click(
        at.session_state,
        {"lat": 23.0300, "lng": 72.5720},
        "Add delivery stop",
        _road_graph(),
    )
    assert changed
    at.sidebar.radio[0].set_value("Compare Algorithms").run()
    assert at.session_state["scenario_results"] is None
    assert at.session_state["scenario_status"] == "stale"
    assert scenario_signature(at.session_state) != signature
    warning_text = " ".join(str(item.value) for item in at.warning).lower()
    assert "changed" in warning_text or "invalidated" in warning_text
    assert any("Not run yet." in str(item.value) for item in at.info)


def test_undo_and_clear_buttons_update_shared_state() -> None:
    at = _app().run()
    road = _road_graph()
    handle_map_click(
        at.session_state,
        {"lat": 23.0225, "lng": 72.5714},
        "Set/replace depot",
        road,
    )
    handle_map_click(
        at.session_state,
        {"lat": 23.0260, "lng": 72.5750},
        "Add delivery stop",
        road,
    )
    at.run()
    labels = [button.label for button in at.button]
    assert "Undo" in labels
    assert "Clear Stops" in labels
    assert "Clear Scenario" in labels
    next(button for button in at.button if button.label == "Undo").click().run()
    assert at.session_state["scenario_stops"] == []
    assert at.session_state["scenario_depot"] is not None
    at.session_state["last_processed_click"] = None
    handle_map_click(
        at.session_state,
        {"lat": 23.0280, "lng": 72.5680},
        "Add delivery stop",
        road,
    )
    at.run()
    next(button for button in at.button if button.label == "Clear Stops").click().run()
    assert at.session_state["scenario_stops"] == []
    next(button for button in at.button if button.label == "Clear Scenario").click().run()
    assert at.session_state["scenario_depot"] is None
    assert at.session_state["scenario_stops"] == []
