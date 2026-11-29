"""Session-backed Streamlit interface for RouteBench."""

from __future__ import annotations

import json
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import folium
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from streamlit_folium import st_folium

from routebench.algorithms.nearest_neighbor import nearest_neighbor
from routebench.algorithms.ortools_route import ortools_route
from routebench.algorithms.two_opt import two_opt
from routebench.geography import (
    AHMEDABAD_CENTER,
    AHMEDABAD_PLACE,
    MAX_SNAP_DISTANCE_METRES,
    OSM_ATTRIBUTION,
    STUDY_RADIUS_METRES,
    load_ahmedabad_graph,
    shortest_distance_matrix,
)
from routebench.schema import RouteInstance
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

PROJECT_DIR = Path(__file__).resolve().parents[3]
CACHE_PATH = PROJECT_DIR / "data" / "cache" / "ahmedabad_drive.graphml"
AUDIT_PATH = PROJECT_DIR / "data" / "processed" / "amazon_audit.json"
PAGES = [
    "Build a Route",
    "Compare Algorithms",
    "Experiments",
    "How It Works",
    "Data & Assumptions",
]
RESULT_COLOURS = {
    "Nearest neighbour": "#dc2626",
    "Nearest neighbour + 2-opt": "#059669",
    "OR-Tools RoutingModel": "#7c3aed",
}


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


@st.cache_resource(show_spinner="Loading cached Ahmedabad road network…")
def cached_road_graph() -> nx.MultiDiGraph:
    """Keep the downloaded OSM graph in process memory across Streamlit reruns."""
    return load_ahmedabad_graph(CACHE_PATH)


@st.cache_data(show_spinner=False)
def cached_road_costs(
    _graph: nx.MultiDiGraph,
    node_ids: tuple[int, ...],
    graph_cache_token: tuple[int, int],
) -> tuple[
    list[list[float]],
    list[list[list[tuple[float, float]]]],
]:
    """Cache pairwise shortest distances and route geometries by scenario."""
    del graph_cache_token
    return shortest_distance_matrix(_graph, list(node_ids))


def get_graph() -> nx.MultiDiGraph | None:
    try:
        return cached_road_graph()
    except (
        OSError,
        ValueError,
        TypeError,
        ImportError,
        nx.NetworkXException,
        requests.RequestException,
    ) as error:
        st.error(f"Ahmedabad road network unavailable: {error}")
        return None


def create_base_map() -> folium.Map:
    map_object = folium.Map(
        location=list(AHMEDABAD_CENTER),
        zoom_start=13,
        tiles="OpenStreetMap",
        attr=OSM_ATTRIBUTION,
        control_scale=True,
    )
    folium.Circle(
        location=list(AHMEDABAD_CENTER),
        radius=STUDY_RADIUS_METRES,
        color="#0f172a",
        weight=2,
        fill=False,
        dash_array="6",
        tooltip=f"Study area ({STUDY_RADIUS_METRES:,} m radius)",
    ).add_to(map_object)
    return map_object


def add_scenario_markers(
    parent: folium.Map | folium.FeatureGroup,
    state: Any,
    *,
    show_numbers: bool,
    show_snapped: bool,
) -> None:
    depot = state.get("scenario_depot")
    items = ([depot] if depot else []) + list(state.get("scenario_stops", []))
    for index, item in enumerate(items):
        is_depot = item["id"] == "Depot"
        label = "Depot" if is_depot else item["id"]
        number = "D" if is_depot else (index if show_numbers else "•")
        clicked = (item["clicked_latitude"], item["clicked_longitude"])
        snapped = (item["snapped_latitude"], item["snapped_longitude"])
        popup_html = (
            f"{label}<br>"
            f"Clicked: {clicked[0]:.6f}, {clicked[1]:.6f}<br>"
            f"Snapped road node {item['node_id']}: "
            f"{snapped[0]:.6f}, {snapped[1]:.6f}<br>"
            f"Snap distance: {item['snap_distance_metres']:.1f} m<br>"
            "Delivery stops are simulated. Distances are modeled road distances."
        )
        folium.CircleMarker(
            clicked,
            radius=8 if is_depot else 7,
            color="#f97316" if is_depot else "#2563eb",
            fill=True,
            fill_opacity=0.85,
            tooltip=label,
            popup=folium.Popup(popup_html, max_width=320),
        ).add_to(parent)
        if show_snapped:
            folium.Marker(
                snapped,
                tooltip=f"{label} (snapped road node)",
                popup=folium.Popup(popup_html, max_width=320),
                icon=folium.DivIcon(
                    html=(
                        '<div style="font-size:16px;color:#0f172a;'
                        'font-weight:bold;text-shadow:1px 1px white">'
                        f"{number}</div>"
                    )
                ),
            ).add_to(parent)
            if clicked != snapped:
                folium.PolyLine(
                    [clicked, snapped],
                    color="#64748b",
                    weight=1,
                    dash_array="4",
                    tooltip=(
                        f"{label} snap offset: {item['snap_distance_metres']:.1f} m "
                        "(clicked point is not the snapped road point)"
                    ),
                ).add_to(parent)


def scenario_overlay(
    state: Any,
    *,
    show_numbers: bool,
    show_snapped: bool,
) -> folium.FeatureGroup:
    group = folium.FeatureGroup(name="scenario")
    add_scenario_markers(
        group,
        state,
        show_numbers=show_numbers,
        show_snapped=show_snapped,
    )
    return group


def route_overlays(
    state: Any,
    visible_algorithms: list[str],
) -> list[folium.FeatureGroup]:
    result = state.get("scenario_results")
    if not result:
        return []
    groups: list[folium.FeatureGroup] = []
    legs = result["legs"]
    node_ids = result["node_ids"]
    indices = {node: index for index, node in enumerate(node_ids)}
    for algorithm in visible_algorithms:
        order = result["routes"].get(algorithm)
        if not order:
            continue
        group = folium.FeatureGroup(name=algorithm)
        for leg_number, (origin, destination) in enumerate(pairwise(order), start=1):
            coordinates = legs[indices[origin]][indices[destination]]
            if not coordinates:
                continue
            folium.PolyLine(
                coordinates,
                color=RESULT_COLOURS[algorithm],
                weight=5,
                opacity=0.8,
                tooltip=(
                    f"{algorithm}, leg {leg_number}: "
                    f"{result['matrix'][indices[origin]][indices[destination]]:.1f} m "
                    "(modeled road distance)"
                ),
            ).add_to(group)
        groups.append(group)
    return groups


def render_interactive_map(
    feature_groups: list[folium.FeatureGroup],
    *,
    widget_key: str,
    returned_objects: list[str],
) -> dict[str, Any] | None:
    map_object = create_base_map()
    map_kwargs: dict[str, Any] = {}
    if st.session_state.get("force_map_view"):
        map_kwargs["center"] = list(st.session_state["map_view_center"])
        map_kwargs["zoom"] = int(st.session_state["map_view_zoom"])
        st.session_state["force_map_view"] = False
    return st_folium(
        map_object,
        height=650,
        use_container_width=True,
        returned_objects=returned_objects,
        feature_group_to_add=feature_groups,
        key=widget_key,
        **map_kwargs,
    )


def scenario_table(state: Any) -> pd.DataFrame:
    rows = []
    depot = state.get("scenario_depot")
    if depot:
        rows.append(
            {
                "ID": depot["id"],
                "Type": "Depot",
                "Clicked location": (
                    f"{depot['clicked_latitude']:.6f}, "
                    f"{depot['clicked_longitude']:.6f}"
                ),
                "Snapped road location": (
                    f"{depot['snapped_latitude']:.6f}, "
                    f"{depot['snapped_longitude']:.6f}"
                ),
                "Snap distance (m)": round(depot["snap_distance_metres"], 1),
            }
        )
    for stop in state.get("scenario_stops", []):
        rows.append(
            {
                "ID": stop["id"],
                "Type": "Simulated delivery stop",
                "Clicked location": (
                    f"{stop['clicked_latitude']:.6f}, "
                    f"{stop['clicked_longitude']:.6f}"
                ),
                "Snapped road location": (
                    f"{stop['snapped_latitude']:.6f}, "
                    f"{stop['snapped_longitude']:.6f}"
                ),
                "Snap distance (m)": round(stop["snap_distance_metres"], 1),
            }
        )
    return pd.DataFrame(rows)


def run_route_comparison(
    state: Any,
    graph: nx.MultiDiGraph,
) -> None:
    """Compute one matrix and run all algorithms against the same instance."""
    depot = state["scenario_depot"]
    stops = state["scenario_stops"]
    node_ids = (int(depot["node_id"]), *(int(stop["node_id"]) for stop in stops))
    try:
        cache_stat = CACHE_PATH.stat()
        graph_token = (cache_stat.st_size, cache_stat.st_mtime_ns)
    except OSError:
        graph_token = (len(graph.nodes), len(graph.edges))

    preparation_started = time.perf_counter()
    with st.spinner("Computing shortest road distances between stops…"):
        matrix, legs = cached_road_costs(graph, node_ids, graph_token)
    preparation_seconds = time.perf_counter() - preparation_started
    if not np.isfinite(matrix).all():
        raise ValueError(
            "At least one selected location has no directed road path to another."
        )

    names = tuple(str(node_id) for node_id in node_ids)
    route = RouteInstance(
        route_id="ahmedabad-simulated",
        node_ids=names,
        start_node_id=names[0],
        end_node_id=None,
        cost_matrix=np.asarray(matrix, dtype=np.float64),
        cost_unit="metres",
        cost_source="OpenStreetMap shortest road distance via OSMnx",
        route_mode="closed",
    )
    algorithms = {
        "Nearest neighbour": nearest_neighbor,
        "Nearest neighbour + 2-opt": two_opt,
        "OR-Tools RoutingModel": lambda instance: ortools_route(
            instance,
            time_limit_seconds=5,
            cost_scale=1,
        ),
    }

    outputs = {}
    with st.spinner("Running the three routing algorithms…"):
        for name, algorithm in algorithms.items():
            outputs[name] = algorithm(route)

    state["scenario_results"] = {
        "signature": scenario_signature(state),
        "node_ids": names,
        "matrix": matrix,
        "legs": legs,
        "routes": {
            name: list(output.order)
            for name, output in outputs.items()
            if output.status == "feasible"
        },
        "rows": [
            {
                "algorithm": name,
                "status": output.status,
                "route_distance_metres": output.cost,
                "optimization_runtime_seconds": output.runtime_seconds,
                "cost_source": route.cost_source,
                "cost_unit": route.cost_unit,
                "settings": output.metadata,
            }
            for name, output in outputs.items()
        ],
        "cost_preparation_seconds": preparation_seconds,
        "cache_hit_or_computation_seconds": preparation_seconds,
    }
    state["scenario_result_signature"] = scenario_signature(state)
    state["scenario_status"] = "complete"


def render_status_banner() -> None:
    if st.session_state.get("scenario_status") == "stale":
        st.warning(
            "Scenario changed. Previous route results were cleared. "
            "Run the comparison again."
        )
    elif st.session_state.get("scenario_results") is None:
        st.sidebar.caption("Last run: Not run yet.")
    elif results_are_current(st.session_state):
        st.sidebar.success("Results saved for the current scenario.")


def render_build_page(graph: nx.MultiDiGraph | None) -> None:
    st.title("Build a Route")
    st.caption(
        "Real Ahmedabad OSM road geography; hypothetical simulated delivery stops. "
        "No live traffic or company operations are represented."
    )
    if graph is None:
        st.info("Scenario placement is unavailable until road data loads.")
        return

    st.caption(
        f"{OSM_ATTRIBUTION} · {len(graph.nodes):,} road nodes · "
        f"{len(graph.edges):,} directed road segments · "
        f"study radius {STUDY_RADIUS_METRES:,} m"
    )
    controls, map_column = st.columns([0.3, 0.7], gap="large")
    skip_map_click = False
    with controls:
        placement_mode = st.radio(
            "Placement mode",
            [
                "Set/replace depot",
                "Add delivery stop",
                "Remove nearest stop",
            ],
            key="placement_mode",
        )
        show_numbers = st.toggle("Show numbered stops", value=True, key="build-numbers")
        show_snapped = st.toggle(
            "Show road-snapped locations",
            value=True,
            key="build-snapped",
        )
        st.caption(
            f"Maximum road snap distance: {MAX_SNAP_DISTANCE_METRES} m. "
            "The snapped road node is not the original click."
        )
        clicked = st.session_state.get("last_clicked_location")
        if clicked:
            st.write(
                "Last clicked location: "
                f"{clicked['latitude']:.6f}, {clicked['longitude']:.6f}"
            )
        selected = st.session_state.get("selected_stop")
        if selected:
            st.write(f"Selected marker: {selected}")
        notice = st.session_state.get("scenario_notice")
        if notice:
            st.info(notice)

        undo_col, clear_stops_col = st.columns(2)
        if undo_col.button(
            "Undo",
            disabled=not st.session_state["scenario_undo"],
            width="stretch",
        ) and undo_scenario(st.session_state):
            st.session_state["scenario_notice"] = "Last scenario edit undone."
            skip_map_click = True
        if clear_stops_col.button(
            "Clear Stops",
            disabled=not st.session_state["scenario_stops"],
            width="stretch",
        ):
            clear_stops(st.session_state)
            st.session_state["scenario_notice"] = "Delivery stops cleared."
            skip_map_click = True
        if st.button(
            "Clear Scenario",
            disabled=(
                st.session_state["scenario_depot"] is None
                and not st.session_state["scenario_stops"]
            ),
            width="stretch",
        ):
            clear_scenario(st.session_state)
            st.session_state["scenario_notice"] = "Scenario cleared."
            skip_map_click = True
        if st.button("Reset map view", width="stretch"):
            st.session_state["map_view_center"] = AHMEDABAD_CENTER
            st.session_state["map_view_zoom"] = 13
            st.session_state["force_map_view"] = True
            skip_map_click = True

        scenario_data = scenario_table(st.session_state)
        if scenario_data.empty:
            st.info("Place a depot and at least two simulated delivery stops.")
        else:
            st.dataframe(
                scenario_data,
                width="stretch",
                hide_index=True,
            )

    with map_column:
        map_output = render_interactive_map(
            [
                scenario_overlay(
                    st.session_state,
                    show_numbers=show_numbers,
                    show_snapped=show_snapped,
                )
            ],
            widget_key="build-map",
            returned_objects=[
                "last_clicked",
                "last_object_clicked",
                "last_object_clicked_tooltip",
                "last_object_clicked_popup",
            ],
        )
        if not map_output:
            return
        last_clicked = map_output.get("last_clicked")
        object_clicked = map_output.get("last_object_clicked")
        tooltip = map_output.get("last_object_clicked_tooltip")
        popup = map_output.get("last_object_clicked_popup")
        if tooltip:
            st.session_state["selected_stop"] = tooltip
        elif popup:
            st.session_state["selected_stop"] = str(popup).split("<br>")[0]
        if last_clicked and skip_map_click:
            remember_processed_click(st.session_state, last_clicked)
            return
        if last_clicked and object_clicked:
            remember_processed_click(st.session_state, last_clicked)
            return
        if last_clicked:
            changed, message = handle_map_click(
                st.session_state,
                last_clicked,
                placement_mode,
                graph,
            )
            if changed or message != "This map click was already processed.":
                st.session_state["scenario_notice"] = message
                st.rerun()


def render_compare_page(graph: nx.MultiDiGraph | None) -> None:
    st.title("Compare Algorithms")
    st.caption(
        "All methods use this saved stop set, the same OSM shortest-distance "
        "matrix, and a closed route returning to the depot."
    )
    valid = scenario_is_valid(st.session_state, graph is not None)
    depot = st.session_state.get("scenario_depot")
    stop_count = len(st.session_state.get("scenario_stops", []))
    st.write(
        f"Depot: {'placed' if depot else 'not placed'} · "
        f"Simulated delivery stops: {stop_count}"
    )

    if st.session_state.get("scenario_status") == "stale":
        st.warning(
            "Scenario changed; previous results were invalidated. "
            "Run comparison again."
        )
    if st.session_state.get("scenario_results") is None:
        st.info("Not run yet.")

    run_clicked = st.button(
        "Run comparison",
        type="primary",
        disabled=not valid,
        help="Place a depot and at least two stops, and load the road graph first.",
    )
    if run_clicked and graph is not None:
        try:
            run_route_comparison(st.session_state, graph)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            nx.NetworkXException,
        ) as error:
            st.session_state["scenario_results"] = None
            st.session_state["scenario_result_signature"] = None
            st.session_state["scenario_status"] = "error"
            st.error(f"Route comparison failed: {error}")

    results = st.session_state.get("scenario_results")
    if not results or not results_are_current(st.session_state):
        return

    result_frame = pd.DataFrame(results["rows"])
    st.caption(
        "Distances are modeled shortest-road distances in metres, not live "
        "traffic ETAs. Route preparation time is separate from solver runtime. "
        "Delivery stops are simulated."
    )
    st.dataframe(result_frame, width="stretch", hide_index=True)
    st.metric(
        "Road-cost preparation (seconds)",
        f"{results['cost_preparation_seconds']:.4f}",
    )
    route_toggles = st.columns(3)
    visible = []
    for index, algorithm in enumerate(RESULT_COLOURS):
        if route_toggles[index].checkbox(
            algorithm,
            value=True,
            key=f"route-visible-{algorithm}",
        ):
            visible.append(algorithm)
    map_controls_left, map_controls_right, map_controls_reset = st.columns(3)
    show_numbers = map_controls_left.toggle(
        "Show numbered stops",
        value=True,
        key="compare-numbered-stops",
    )
    show_snapped = map_controls_right.toggle(
        "Show road-snapped locations",
        value=True,
        key="compare-snapped-locations",
    )
    if map_controls_reset.button("Reset map view", key="reset-compare-map"):
        st.session_state["map_view_center"] = AHMEDABAD_CENTER
        st.session_state["map_view_zoom"] = 13
        st.session_state["force_map_view"] = True

    groups = route_overlays(st.session_state, visible)
    groups.append(
        scenario_overlay(
            st.session_state,
            show_numbers=show_numbers,
            show_snapped=show_snapped,
        )
    )
    map_output = render_interactive_map(
        groups,
        widget_key="compare-map",
        returned_objects=[
            "last_object_clicked_tooltip",
            "last_object_clicked_popup",
        ],
    )
    if map_output:
        tooltip = map_output.get("last_object_clicked_tooltip")
        popup = map_output.get("last_object_clicked_popup")
        if tooltip:
            st.write(f"Selected marker: {tooltip}")
        elif popup:
            st.write(f"Selected marker: {str(popup).split('<br>')[0]}")

    with st.expander("Stop sequence and road-leg details"):
        if not results["routes"]:
            st.error("No feasible route was returned for the current scenario.")
            return
        selected_algorithm = st.selectbox(
            "Algorithm",
            list(results["routes"]),
            key="compare-route-details",
        )
        order = results["routes"][selected_algorithm]
        matrix = results["matrix"]
        names = results["node_ids"]
        positions = {node: index for index, node in enumerate(names)}
        rows = []
        for position, node in enumerate(order):
            previous = order[position - 1] if position else None
            following = order[position + 1] if position < len(order) - 1 else None
            rows.append(
                {
                    "Route position": position,
                    "Node": node,
                    "Previous leg (m)": (
                        matrix[positions[previous]][positions[node]]
                        if previous is not None
                        else None
                    ),
                    "Next leg (m)": (
                        matrix[positions[node]][positions[following]]
                        if following is not None
                        else None
                    ),
                }
            )
        st.dataframe(rows, width="stretch", hide_index=True)


def render_experiments_page() -> None:
    st.title("Experiments")
    results = st.session_state.get("scenario_results")
    if not results_are_current(st.session_state):
        st.info("Not run yet.")
        return
    rows = results["rows"]
    st.write(
        "This session contains one scenario comparison. Multi-seed "
        "stop-count experiments have not been run."
    )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    figure = px.scatter(
        pd.DataFrame(rows),
        x="optimization_runtime_seconds",
        y="route_distance_metres",
        color="algorithm",
        hover_data=["status", "cost_source", "cost_unit"],
        title="Modeled road distance versus optimization runtime",
    )
    st.plotly_chart(figure, width="stretch")
    st.download_button(
        "Download current comparison (CSV)",
        data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
        file_name="routebench_current_scenario.csv",
        mime="text/csv",
    )


def render_how_it_works_page() -> None:
    st.title("How It Works")
    st.markdown(
        """
        1. Click the map to define one depot and simulated delivery stops.
        2. Each click is checked against the configured Ahmedabad study area.
        3. OSMnx snaps the clicked coordinate to its nearest road-network node
           (`nearest_nodes` with X=longitude, Y=latitude).
        4. Cached shortest-road distances form one directed stop-to-stop matrix.
        5. Nearest neighbour, nearest neighbour + 2-opt, and OR-Tools receive
           the same matrix and closed-route rule.
        6. Route distance is recomputed in original metre units; optimization
           runtime excludes OSM loading and road-cost preparation.
        """
    )
    st.write(
        "**Nearest neighbour** greedily visits the cheapest unvisited stop. "
        "**2-opt** improves that order by reversing route sections. "
        "**OR-Tools RoutingModel** searches for a lower-cost route under a "
        "time limit; no optimality claim is made."
    )
    st.write(
        "A lower modeled road distance is not proof of actual travel-time, "
        "fuel, delivery-cost, or emissions savings."
    )


def render_data_page() -> None:
    st.title("Data & Assumptions")
    st.subheader("Ahmedabad road network")
    st.write(f"**Place:** {AHMEDABAD_PLACE}")
    st.write(f"**Road data:** {OSM_ATTRIBUTION}")
    st.write(f"**Study radius:** {STUDY_RADIUS_METRES:,} metres")
    st.write(
        "OSM road geometry is real. Depot and delivery-stop choices are "
        "simulated, not actual commercial activity."
    )
    st.write(
        "**Objective:** shortest directed road distance in metres. "
        "This application does not model live traffic, travel-time ETAs, "
        "service times, capacity, or package constraints."
    )
    st.write(
        "**Snapping:** clicked coordinates are retained and displayed separately "
        "from their nearest road-node locations. Clicks more than "
        f"{MAX_SNAP_DISTANCE_METRES} metres from a road are rejected."
    )
    audit = read_json(AUDIT_PATH)
    if audit:
        st.subheader("Separate Amazon audit")
        st.write(
            "The audited Amazon fields and data are a separate benchmark mode. "
            "Its coordinates are not placed on the Ahmedabad map because their "
            "mapping suitability and route semantics have not been verified."
        )
        st.write(
            f"Audit status: {audit.get('status')}; "
            f"dataset version: {audit['source']['dataset_version']}."
        )
    st.subheader("Reproducibility")
    if results_are_current(st.session_state):
        st.dataframe(
            pd.DataFrame(st.session_state["scenario_results"]["rows"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Not run yet.")


st.set_page_config(
    page_title="RouteBench — Last-Mile Routing Lab",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] { background: #f8fafc; }
    .stMetric { background: #f8fafc; padding: 0.6rem; border-radius: 0.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

initialize_state(st.session_state)
st.sidebar.title("RouteBench")
st.sidebar.caption("Interactive Last-Mile Routing Lab")
page = st.sidebar.radio("Navigation", PAGES, key="routebench_page")
render_status_banner()

if page == "Build a Route":
    render_build_page(get_graph())
elif page == "Compare Algorithms":
    render_compare_page(get_graph())
elif page == "Experiments":
    render_experiments_page()
elif page == "How It Works":
    render_how_it_works_page()
else:
    render_data_page()
