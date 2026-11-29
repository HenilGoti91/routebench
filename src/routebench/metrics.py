"""Route quality and runtime metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AlgorithmResult:
    """Result returned by every route algorithm."""

    route_id: str
    algorithm: str
    order: tuple[str, ...]
    cost: float
    status: str
    runtime_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)
