"""Unified thread-safe VectorStore managing BruteForce, KDTree, and HNSW indices."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

from app.algorithms.brute_force import BruteForce
from app.algorithms.hnsw import HNSW
from app.algorithms.kd_tree import KDTree
from app.config import DEMO_DIMS, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH, HNSW_M, HNSW_SEED
from app.core.distance_metrics import get_dist_fn
from app.core.embeddings import DEMO_VECTORS, VectorItem


@dataclass
class SearchHit:
    """Single nearest-neighbor search match."""

    id: int
    metadata: str
    category: str
    embedding: list[float]
    distance: float


@dataclass
class SearchResult:
    """Search output with matched hits, latency in microseconds, and parameters."""

    hits: list[SearchHit]
    latency_us: int
    algo: str
    metric: str


@dataclass
class BenchmarkResult:
    """Latency comparison across all three search algorithms."""

    bruteforce_us: int
    kdtree_us: int
    hnsw_us: int
    item_count: int


class VectorStore:
    """Thread-safe vector database backed by BruteForce, KD-Tree, and HNSW."""

    def __init__(
        self,
        dims: int = DEMO_DIMS,
        m: int = HNSW_M,
        ef_construction: int = HNSW_EF_CONSTRUCTION,
        ef_search: int = HNSW_EF_SEARCH,
    ) -> None:
        self.dims: int = dims
        self._store: dict[int, VectorItem] = {}
        self._bf = BruteForce()
        self._kdt = KDTree(dims)
        self._hnsw = HNSW(
            m=m,
            ef_construction=ef_construction,
            ef_search=ef_search,
            seed=HNSW_SEED,
        )
        self._lock = threading.RLock()
        self._next_id: int = 1

    def insert(
        self,
        metadata: str,
        category: str,
        embedding: Sequence[float],
        metric: str = "cosine",
    ) -> int:
        """Insert a vector with metadata and category into all three indices."""
        if len(embedding) != self.dims:
            raise ValueError(f"Expected {self.dims}D vector, got {len(embedding)}D")
        dist_fn = get_dist_fn(metric)
        with self._lock:
            item = VectorItem(
                id=self._next_id,
                metadata=metadata,
                category=category or "default",
                emb=[float(x) for x in embedding],
            )
            self._next_id += 1
            self._store[item.id] = item
            self._bf.insert(item)
            self._kdt.insert(item)
            self._hnsw.insert(item, dist_fn)
            return item.id

    def get(self, item_id: int) -> VectorItem | None:
        """Retrieve a single vector item by ID."""
        with self._lock:
            return self._store.get(item_id)

    def remove(self, item_id: int) -> bool:
        """Delete a vector by ID from all indices and rebuild KD-Tree."""
        with self._lock:
            if item_id not in self._store:
                return False
            del self._store[item_id]
            self._bf.remove(item_id)
            self._hnsw.remove(item_id)
            self._kdt.rebuild(list(self._store.values()))
            return True

    def search(
        self,
        query: Sequence[float],
        k: int = 5,
        metric: str = "cosine",
        algo: str = "hnsw",
        ef_search: int | None = None,
    ) -> SearchResult:
        """Run k-NN search using the specified algorithm and distance metric."""
        if len(query) != self.dims:
            raise ValueError(f"Need {self.dims}D vector, got {len(query)}D")
        k = max(1, k)
        algo_norm = algo.lower()
        metric_norm = metric.lower()
        dist_fn = get_dist_fn(metric_norm)

        with self._lock:
            t0 = time.perf_counter_ns()
            if algo_norm == "bruteforce":
                raw = self._bf.knn(query, k, dist_fn)
            elif algo_norm == "kdtree":
                raw = self._kdt.knn(query, k, dist_fn)
            else:
                algo_norm = "hnsw"
                raw = self._hnsw.knn(query, k, dist_fn, ef=ef_search)
            elapsed_us = max(1, (time.perf_counter_ns() - t0) // 1000)

            hits: list[SearchHit] = []
            for dist, item_id in raw:
                item = self._store.get(item_id)
                if item is not None:
                    hits.append(
                        SearchHit(
                            id=item.id,
                            metadata=item.metadata,
                            category=item.category,
                            embedding=list(item.emb),
                            distance=float(dist),
                        )
                    )
            return SearchResult(
                hits=hits,
                latency_us=int(elapsed_us),
                algo=algo_norm,
                metric=metric_norm,
            )

    def benchmark(
        self,
        query: Sequence[float],
        k: int = 5,
        metric: str = "cosine",
    ) -> BenchmarkResult:
        """Benchmark BruteForce, KD-Tree, and HNSW on the same query."""
        if len(query) != self.dims:
            raise ValueError(f"Need {self.dims}D vector, got {len(query)}D")
        k = max(1, k)
        dist_fn = get_dist_fn(metric)

        with self._lock:
            t0 = time.perf_counter_ns()
            self._bf.knn(query, k, dist_fn)
            bf_us = max(1, (time.perf_counter_ns() - t0) // 1000)

            t1 = time.perf_counter_ns()
            self._kdt.knn(query, k, dist_fn)
            kd_us = max(1, (time.perf_counter_ns() - t1) // 1000)

            t2 = time.perf_counter_ns()
            self._hnsw.knn(query, k, dist_fn)
            hnsw_us = max(1, (time.perf_counter_ns() - t2) // 1000)

            return BenchmarkResult(
                bruteforce_us=int(bf_us),
                kdtree_us=int(kd_us),
                hnsw_us=int(hnsw_us),
                item_count=len(self._store),
            )

    def all(self, category: str | None = None) -> list[VectorItem]:
        """Return all stored items, optionally filtered by category."""
        with self._lock:
            items = list(self._store.values())
            if category:
                cat_lower = category.lower()
                items = [item for item in items if item.category.lower() == cat_lower]
            items.sort(key=lambda item: item.id)
            return items

    def hnsw_info(self) -> dict[str, Any]:
        """Return HNSW graph statistics and topology."""
        with self._lock:
            return self._hnsw.get_info()

    def size(self) -> int:
        """Return total number of stored vectors."""
        with self._lock:
            return len(self._store)


def load_demo_vectors(store: VectorStore) -> None:
    """Populate the store with the 20 original 16D demo vectors."""
    for metadata, category, emb in DEMO_VECTORS:
        store.insert(metadata=metadata, category=category, embedding=emb, metric="cosine")
