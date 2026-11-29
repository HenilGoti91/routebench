from __future__ import annotations

from typing import Any

import networkx as nx

from routebench.ui.scenario_state import (
    clear_scenario,
    clear_stops,
    handle_map_click,
    initialize_state,
    remember_processed_click,
    results_are_current,
    scenario_is_valid,
    scenario_signature,
    undo_scenario,
)


def small_road_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node(1, y=23.0225, x=72.5714)
    graph.add_node(2, y=23.0225, x=72.5724)
    graph.add_node(3, y=23.0235, x=72.5714)
    graph.add_node(4, y=23.0235, x=72.5724)
    graph.add_edges_from(
        [
            (1, 2, {"length": 100}),
            (2, 1, {"length": 100}),
            (2, 3, {"length": 100}),
            (3, 2, {"length": 100}),
            (3, 4, {"length": 100}),
            (4, 3, {"length": 100}),
            (1, 4, {"length": 150}),
            (4, 1, {"length": 150}),
        ]
    )
    return graph


def click(
    state: dict[str, Any],
    graph: nx.MultiDiGraph,
    latitude: float,
    longitude: float,
    mode: str,
    generation: int = 0,
) -> tuple[bool, str]:
    return handle_map_click(
        state,
        {"lat": latitude, "lng": longitude},
        mode,
        graph,
        map_generation=generation,
    )


def test_map_clicks_persist_and_duplicate_component_events_are_ignored() -> None:
    state: dict[str, Any] = {}
    initialize_state(state)
    graph = small_road_graph()

    changed, _ = click(state, graph, 23.0225, 72.5714, "Set/replace depot", 0)
    assert changed
    depot_node = state["scenario_depot"]["node_id"]
    changed, message = click(
        state, graph, 23.0225, 72.5724, "Add delivery stop", 1
    )
    assert changed
    assert state["scenario_stops"][0]["id"] == "Stop 1"
    assert state["scenario_stops"][0]["node_id"] != depot_node
    assert "snapped" in message
    assert "Clicked" in message

    changed, message = click(
        state, graph, 23.0225, 72.5724, "Add delivery stop", 1
    )
    assert not changed
    assert "already processed" in message
    assert len(state["scenario_stops"]) == 1

    changed, message = click(
        state, graph, 23.0225, 72.5724, "Add delivery stop", 99
    )
    assert not changed
    assert len(state["scenario_stops"]) == 1


def test_widget_rerun_does_not_replay_lingering_click_after_undo() -> None:
    state: dict[str, Any] = {}
    initialize_state(state)
    graph = small_road_graph()
    click(state, graph, 23.0225, 72.5714, "Set/replace depot")
    click(state, graph, 23.0225, 72.5724, "Add delivery stop")
    assert undo_scenario(state)
    assert state["scenario_stops"] == []
    lingering = {"lat": 23.0225, "lng": 72.5724}
    remember_processed_click(state, lingering)
    changed, message = handle_map_click(
        state,
        lingering,
        "Add delivery stop",
        graph,
    )
    assert not changed
    assert "already processed" in message
    assert state["scenario_stops"] == []
    assert state["scenario_depot"] is not None


def test_scenario_edit_invalidates_results_undo_and_clear_work() -> None:
    state: dict[str, Any] = {}
    initialize_state(state)
    graph = small_road_graph()

    click(state, graph, 23.0225, 72.5714, "Set/replace depot", 0)
    click(state, graph, 23.0225, 72.5724, "Add delivery stop", 1)
    click(state, graph, 23.0235, 72.5714, "Add delivery stop", 2)
    assert scenario_is_valid(state, graph_loaded=True)

    state["scenario_results"] = {"rows": []}
    state["scenario_result_signature"] = scenario_signature(state)
    state["scenario_status"] = "complete"
    old_signature = scenario_signature(state)
    assert results_are_current(state)

    changed, _ = click(
        state, graph, 23.0235, 72.5724, "Add delivery stop", 3
    )
    assert changed
    assert state["scenario_results"] is None
    assert state["scenario_status"] == "stale"
    assert scenario_signature(state) != old_signature
    assert not results_are_current(state)

    assert undo_scenario(state)
    assert len(state["scenario_stops"]) == 2
    assert state["scenario_results"] is None
    clear_stops(state)
    assert state["scenario_depot"] is not None
    assert state["scenario_stops"] == []
    clear_scenario(state)
    assert state["scenario_depot"] is None
    assert state["scenario_stops"] == []
    assert not scenario_is_valid(state, graph_loaded=True)


def test_map_clicks_reject_out_of_area_and_duplicate_road_nodes() -> None:
    state: dict[str, Any] = {}
    initialize_state(state)
    graph = small_road_graph()

    changed, message = click(
        state, graph, 23.1, 72.5714, "Set/replace depot", 0
    )
    assert not changed
    assert "outside" in message
    assert state["scenario_depot"] is None

    click(state, graph, 23.0225, 72.5714, "Set/replace depot", 1)
    changed, message = click(
        state, graph, 23.02251, 72.57141, "Add delivery stop", 2
    )
    assert not changed
    assert "already used" in message
    assert state["scenario_stops"] == []
