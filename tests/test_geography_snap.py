from __future__ import annotations

import networkx as nx

from routebench.geography import haversine_metres, snap_point


def test_snap_point_passes_longitude_as_x_and_latitude_as_y() -> None:
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node(10, y=23.0225, x=72.5714)
    graph.add_node(20, y=23.0225, x=72.5800)
    node_id, snapped_lat, snapped_lng, offset = snap_point(graph, 23.0225, 72.5800)
    assert node_id == 20
    assert snapped_lat == 23.0225
    assert snapped_lng == 72.5800
    assert offset < 1
    swapped_would_be_closer_to_first = haversine_metres(
        23.0225, 72.5800, 23.0225, 72.5714
    )
    assert swapped_would_be_closer_to_first > 100
