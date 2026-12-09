"""Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor graph."""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from app.core.distance_metrics import DistFn
from app.core.embeddings import VectorItem


@dataclass
class HNSWNode:
    """A node in the multilayer HNSW graph."""

    item: VectorItem
    max_layer: int
    neighbors: list[list[int]] = field(default_factory=list)


class HNSW:
    """Multilayer Hierarchical Navigable Small World graph index."""

    def __init__(
        self,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 42,
    ) -> None:
        if m < 2:
            raise ValueError("M must be at least 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")

        self.M: int = m
        self.M0: int = 2 * m
        self.ef_construction: int = ef_construction
        self.ef_search: int = ef_search
        self.m_l: float = 1.0 / math.log(float(m))
        self._rng: random.Random = random.Random(seed)

        self.graph: dict[int, HNSWNode] = {}
        self.top_layer: int = -1
        self.entry_pt: int = -1

    def _rand_level(self) -> int:
        """Sample a node's maximum layer using an exponentially decaying distribution."""
        u = max(self._rng.random(), 1e-12)
        return int(math.floor(-math.log(u) * self.m_l))

    def _search_layer(
        self,
        query: Sequence[float],
        entry_id: int,
        ef: int,
        layer: int,
        dist_fn: DistFn,
    ) -> list[tuple[float, int]]:
        """Beam search on a single graph layer starting from entry_id."""
        if entry_id not in self.graph:
            return []

        visited: set[int] = {entry_id}
        d0 = dist_fn(query, self.graph[entry_id].item.emb)

        # Min-heap for closest unexplored candidates: (dist, id)
        cands: list[tuple[float, int]] = [(d0, entry_id)]
        # Max-heap (via negative dist) for top-ef found nodes: (-dist, -id, id)
        found: list[tuple[float, int, int]] = [(-d0, -entry_id, entry_id)]

        while cands:
            cd, cid = heapq.heappop(cands)
            worst_found = -found[0][0]
            if len(found) >= ef and cd > worst_found:
                break

            node = self.graph.get(cid)
            if node is None or layer >= len(node.neighbors):
                continue

            for nid in node.neighbors[layer]:
                if nid in visited or nid not in self.graph:
                    continue
                visited.add(nid)
                nd = dist_fn(query, self.graph[nid].item.emb)
                worst_found = -found[0][0]
                if len(found) < ef or nd < worst_found:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, -nid, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        results = [(-neg_d, nid) for neg_d, _, nid in found]
        results.sort(key=lambda pair: (pair[0], pair[1]))
        return results

    @staticmethod
    def _select_neighbors(
        candidates: list[tuple[float, int]], max_m: int
    ) -> list[int]:
        """Select up to max_m nearest neighbor IDs from sorted candidate pairs."""
        return [nid for _, nid in candidates[:max_m]]

    def _prune_neighbors(
        self, node_id: int, layer: int, max_m: int, dist_fn: DistFn
    ) -> None:
        """Prune a node's neighbor list on a layer to at most max_m closest links."""
        node = self.graph.get(node_id)
        if node is None or layer >= len(node.neighbors):
            return
        conn = node.neighbors[layer]
        if len(conn) <= max_m:
            return
        scored = [
            (dist_fn(node.item.emb, self.graph[cid].item.emb), cid)
            for cid in conn
            if cid in self.graph
        ]
        scored.sort(key=lambda pair: (pair[0], pair[1]))
        node.neighbors[layer] = [cid for _, cid in scored[:max_m]]

    def insert(self, item: VectorItem, dist_fn: DistFn) -> None:
        """Insert a vector item into the HNSW multilayer graph."""
        item_id = item.id
        level = self._rand_level()
        self.graph[item_id] = HNSWNode(
            item=item,
            max_layer=level,
            neighbors=[[] for _ in range(level + 1)],
        )

        if self.entry_pt == -1:
            self.entry_pt = item_id
            self.top_layer = level
            return

        ep = self.entry_pt
        # Phase 1: greedy descent from top_layer down to level + 1
        for lc in range(self.top_layer, level, -1):
            if lc < len(self.graph[ep].neighbors):
                closest = self._search_layer(item.emb, ep, 1, lc, dist_fn)
                if closest:
                    ep = closest[0][1]

        # Phase 2: beam search and bidirectional linking from min(top_layer, level) to 0
        for lc in range(min(self.top_layer, level), -1, -1):
            candidates = self._search_layer(
                item.emb, ep, self.ef_construction, lc, dist_fn
            )
            max_m = self.M0 if lc == 0 else self.M
            selected = self._select_neighbors(candidates, max_m)
            self.graph[item_id].neighbors[lc] = list(selected)

            for nid in selected:
                neighbor_node = self.graph.get(nid)
                if neighbor_node is None:
                    continue
                while len(neighbor_node.neighbors) <= lc:
                    neighbor_node.neighbors.append([])
                if item_id not in neighbor_node.neighbors[lc]:
                    neighbor_node.neighbors[lc].append(item_id)
                self._prune_neighbors(nid, lc, max_m, dist_fn)

            if candidates:
                ep = candidates[0][1]

        if level > self.top_layer:
            self.top_layer = level
            self.entry_pt = item_id

    def knn(
        self,
        query: Sequence[float],
        k: int,
        dist_fn: DistFn,
        ef: int | None = None,
    ) -> list[tuple[float, int]]:
        """Search the HNSW graph for k approximate nearest neighbors."""
        if k <= 0 or self.entry_pt == -1 or not self.graph:
            return []

        search_ef = max(ef if ef is not None else self.ef_search, k)
        ep = self.entry_pt

        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.graph[ep].neighbors):
                closest = self._search_layer(query, ep, 1, lc, dist_fn)
                if closest:
                    ep = closest[0][1]

        results = self._search_layer(query, ep, search_ef, 0, dist_fn)
        return results[:k]

    def remove(self, item_id: int) -> bool:
        """Delete a node from the HNSW graph and update entry point/top layer."""
        if item_id not in self.graph:
            return False

        del self.graph[item_id]
        for node in self.graph.values():
            for layer_neighbors in node.neighbors:
                if item_id in layer_neighbors:
                    layer_neighbors[:] = [
                        nid for nid in layer_neighbors if nid != item_id
                    ]

        if not self.graph:
            self.entry_pt = -1
            self.top_layer = -1
        elif self.entry_pt == item_id:
            # Promote the remaining node with the highest max_layer
            best_id, best_node = max(
                self.graph.items(), key=lambda kv: kv[1].max_layer
            )
            self.entry_pt = best_id
            self.top_layer = best_node.max_layer

        return True

    def get_info(self) -> dict[str, Any]:
        """Return graph statistics, layer counts, nodes, and undirected edges."""
        node_count = len(self.graph)
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, int]] = []

        for nid, node in sorted(self.graph.items()):
            nodes.append(
                {
                    "id": nid,
                    "metadata": node.item.metadata,
                    "category": node.item.category,
                    "maxLyr": node.max_layer,
                }
            )
            for lc in range(min(node.max_layer + 1, max_l)):
                nodes_per_layer[lc] += 1
                if lc < len(node.neighbors):
                    for target_id in node.neighbors[lc]:
                        if nid < target_id:
                            edges_per_layer[lc] += 1
                            edges.append({"src": nid, "dst": target_id, "lyr": lc})

        return {
            "topLayer": self.top_layer,
            "nodeCount": node_count,
            "m": self.M,
            "efConstruction": self.ef_construction,
            "efSearch": self.ef_search,
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes,
            "edges": edges,
        }

    def __len__(self) -> int:
        return len(self.graph)
