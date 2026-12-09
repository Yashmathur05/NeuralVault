"""KD-Tree spatial partitioning nearest-neighbor index."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Optional, Sequence

from app.core.distance_metrics import DistFn
from app.core.embeddings import VectorItem


@dataclass
class KDNode:
    """Node in an axis-aligned KD-Tree."""

    item: VectorItem
    left: Optional[KDNode] = None
    right: Optional[KDNode] = None


class KDTree:
    """K-Dimensional Tree for spatial k-nearest-neighbor search."""

    def __init__(self, dims: int) -> None:
        if dims <= 0:
            raise ValueError("dims must be positive")
        self.dims: int = dims
        self.root: Optional[KDNode] = None
        self._count: int = 0

    def insert(self, item: VectorItem) -> None:
        """Insert a vector item into the KD-Tree."""
        if len(item.emb) != self.dims:
            raise ValueError(f"Expected {self.dims}D vector, got {len(item.emb)}D")
        self.root = self._insert_node(self.root, item, 0)
        self._count += 1

    def _insert_node(
        self, node: Optional[KDNode], item: VectorItem, depth: int
    ) -> KDNode:
        if node is None:
            return KDNode(item=item)
        axis = depth % self.dims
        if item.emb[axis] < node.item.emb[axis]:
            node.left = self._insert_node(node.left, item, depth + 1)
        else:
            node.right = self._insert_node(node.right, item, depth + 1)
        return node

    def knn(
        self,
        query: Sequence[float],
        k: int,
        dist_fn: DistFn,
    ) -> list[tuple[float, int]]:
        """Return up to k nearest (distance, id) pairs using branch-and-bound pruning."""
        if k <= 0 or self.root is None:
            return []
        # Max-heap via negative distance: (-dist, -id, id)
        heap: list[tuple[float, int, int]] = []
        self._knn_search(self.root, query, k, 0, dist_fn, heap)
        results = [(-neg_d, item_id) for neg_d, _, item_id in heap]
        results.sort(key=lambda pair: (pair[0], pair[1]))
        return results

    def _knn_search(
        self,
        node: Optional[KDNode],
        query: Sequence[float],
        k: int,
        depth: int,
        dist_fn: DistFn,
        heap: list[tuple[float, int, int]],
    ) -> None:
        if node is None:
            return

        dist = dist_fn(query, node.item.emb)
        entry = (-dist, -node.item.id, node.item.id)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif dist < -heap[0][0]:
            heapq.heapreplace(heap, entry)

        axis = depth % self.dims
        diff = query[axis] - node.item.emb[axis]
        closer = node.left if diff < 0.0 else node.right
        farther = node.right if diff < 0.0 else node.left

        self._knn_search(closer, query, k, depth + 1, dist_fn, heap)
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn_search(farther, query, k, depth + 1, dist_fn, heap)

    def rebuild(self, items: Sequence[VectorItem]) -> None:
        """Rebuild the KD-Tree from scratch using the provided items."""
        self.root = None
        self._count = 0
        for item in items:
            self.insert(item)

    def __len__(self) -> int:
        return self._count
