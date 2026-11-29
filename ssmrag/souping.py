from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .state_backend import StateCapableBackend


def affine_distance_weights(distances: Sequence[float]) -> list[float]:
    if not distances:
        raise ValueError("At least one distance is required")
    if any(not math.isfinite(distance) for distance in distances):
        raise ValueError("Distances must be finite")
    if len(distances) == 1:
        return [1.0]

    farthest = max(distances)
    raw = [farthest - distance for distance in distances]
    total = sum(raw)
    if total <= 0:
        return [1 / len(distances)] * len(distances)
    return [weight / total for weight in raw]


class Souping:
    def __init__(self, backend: StateCapableBackend):
        self.backend = backend

    def merge(
        self,
        states: Sequence[Mapping[str, Any]],
        method: str = "average",
        *,
        distances: Sequence[float] | None = None,
    ) -> Mapping[str, Any]:
        if method == "affine":
            if distances is None or len(distances) != len(states):
                raise ValueError("Affine merging requires one distance per state")
            weights = affine_distance_weights(distances)
        else:
            weights = None
        return self.backend.merge_states(states, method, weights)
