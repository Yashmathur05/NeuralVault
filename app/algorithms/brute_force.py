"""Brute Force exact k-nearest-neighbor search."""

from __future__ import annotations

from typing import Sequence

from app.core.distance_metrics import DistFn
from app.core.embeddings import VectorItem


class BruteForce:
    """Exact linear-scan nearest-neighbor index."""

    def __init__(self) -> None:
        self.items: list[VectorItem] = []

    def insert(self, item: VectorItem) -> None:
        """Insert a vector item into the index."""
        self.items.append(item)

    def remove(self, item_id: int) -> None:
        """Remove a vector item by its ID."""
        self.items = [item for item in self.items if item.id != item_id]

    def knn(
        self,
        query: Sequence[float],
        k: int,
        dist_fn: DistFn,
    ) -> list[tuple[float, int]]:
        """Return up to k nearest (distance, id) pairs sorted by distance."""
        if k <= 0 or not self.items:
            return []
        scored = [(dist_fn(query, item.emb), item.id) for item in self.items]
        scored.sort(key=lambda pair: (pair[0], pair[1]))
        return scored[:k]

    def __len__(self) -> int:
        return len(self.items)
