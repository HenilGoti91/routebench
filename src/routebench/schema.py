"""Canonical route model definitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RouteInstance:
    """A validated single-route instance."""

    route_id: str
    node_ids: tuple[str, ...]
    start_node_id: str
    end_node_id: str | None
    cost_matrix: NDArray[np.float64]
    cost_unit: str
    reference_order: tuple[str, ...] | None = None
    cost_source: str = "not_audited"
    route_mode: str = "open"

    def __post_init__(self) -> None:
        if not self.route_id:
            raise ValueError("route_id must not be empty")
        if not self.node_ids:
            raise ValueError("node_ids must contain at least one node")
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("node_ids must be unique")

        if self.route_mode not in {"open", "closed"}:
            raise ValueError("route_mode must be 'open' or 'closed'")
        if self.start_node_id not in self.node_ids:
            raise ValueError("start_node_id must be present in node_ids")
        if self.end_node_id is not None and self.end_node_id not in self.node_ids:
            raise ValueError("end_node_id must be present in node_ids")
        if self.route_mode == "closed" and self.end_node_id is not None:
            raise ValueError("closed routes must use start_node_id as their end")
        if not self.cost_unit:
            raise ValueError("cost_unit must not be empty")

        matrix = np.asarray(self.cost_matrix, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("cost_matrix must be two-dimensional")
        size = len(self.node_ids)
        if matrix.shape != (size, size):
            raise ValueError(
                f"cost_matrix shape must be ({size}, {size}), got {matrix.shape}"
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("cost_matrix contains missing or infinite costs")
        if np.any(matrix < 0):
            raise ValueError("cost_matrix contains negative costs")

        object.__setattr__(self, "cost_matrix", matrix)
