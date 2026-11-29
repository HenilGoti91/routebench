"""Ahmedabad OSM road-network loading and shortest-road distance helpers."""

from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import osmnx as ox

AHMEDABAD_PLACE = "Ahmedabad, Gujarat, India"
AHMEDABAD_CENTER = (23.0225, 72.5714)
STUDY_RADIUS_METRES = 3_000
MAX_SNAP_DISTANCE_METRES = 500
SNAP_WARNING_METRES = 100
OSM_ATTRIBUTION = "Map data © OpenStreetMap contributors"


def load_ahmedabad_graph(cache_path: Path) -> nx.MultiDiGraph:
    """Load a cached Ahmedabad driving graph or download it with OSMnx."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        graph = ox.load_graphml(cache_path)
        if not isinstance(graph, nx.MultiDiGraph):
            raise TypeError("Cached Ahmedabad graph is not a NetworkX MultiDiGraph")
        return graph

    graph = ox.graph_from_point(
        AHMEDABAD_CENTER,
        dist=STUDY_RADIUS_METRES,
        network_type="drive",
        simplify=True,
    )
    ox.save_graphml(graph, filepath=cache_path)
    return graph


def haversine_metres(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    """Calculate geodesic distance in metres between two coordinates."""
    earth_radius = 6_371_000
    lat_a, lat_b = math.radians(latitude_a), math.radians(latitude_b)
    delta_lat = lat_b - lat_a
    delta_lng = math.radians(longitude_b - longitude_a)
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lng / 2) ** 2
    )
    return 2 * earth_radius * math.asin(math.sqrt(haversine))


def snap_point(
    graph: nx.MultiDiGraph,
    latitude: float,
    longitude: float,
) -> tuple[int, float, float, float]:
    """Snap a click to an OSM road node and return snapped coordinate and offset."""
    node_id = int(
        ox.distance.nearest_nodes(
            graph,
            X=float(longitude),
            Y=float(latitude),
        )
    )
    node = graph.nodes[node_id]
    snapped_latitude = float(node["y"])
    snapped_longitude = float(node["x"])
    offset = haversine_metres(
        latitude,
        longitude,
        snapped_latitude,
        snapped_longitude,
    )
    return node_id, snapped_latitude, snapped_longitude, offset


def snap_random_points(
    graph: nx.MultiDiGraph,
    *,
    stop_count: int,
    seed: int,
) -> tuple[int, list[int]]:
    """Create one deterministic simulated depot and stop set from mapped nodes."""
    import random

    components = (
        list(nx.weakly_connected_components(graph))
        if graph.is_directed()
        else list(nx.connected_components(graph))
    )
    largest = max(components, key=len)
    nodes = list(largest)
    rng = random.Random(seed)
    rng.shuffle(nodes)
    depot = nodes[0]
    stops = nodes[1 : stop_count + 1]
    return int(depot), [int(node) for node in stops]


def shortest_distance_matrix(
    graph: nx.MultiDiGraph,
    node_ids: list[int],
) -> tuple[list[list[float]], list[list[list[tuple[float, float]]]]]:
    """Return road-distance metres and OSM-coordinate route legs."""
    size = len(node_ids)
    matrix = [[0.0] * size for _ in range(size)]
    legs: list[list[list[tuple[float, float]]]] = [
        [[] for _ in range(size)] for _ in range(size)
    ]
    for i, origin in enumerate(node_ids):
        lengths, paths = nx.single_source_dijkstra(
            graph,
            origin,
            weight="length",
        )
        for j, destination in enumerate(node_ids):
            if i == j:
                continue
            distance = lengths.get(destination)
            if distance is None:
                matrix[i][j] = float("inf")
                continue
            matrix[i][j] = float(distance)
            path = paths[destination]
            legs[i][j] = [
                (float(graph.nodes[node]["y"]), float(graph.nodes[node]["x"]))
                for node in path
            ]
    return matrix, legs
