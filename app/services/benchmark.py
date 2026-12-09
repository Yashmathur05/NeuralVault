"""Benchmark service wrapping VectorStore algorithm comparisons."""

from __future__ import annotations

from typing import Any, Sequence

from app.core.vector_store import VectorStore


def run_algorithm_benchmark(
    store: VectorStore,
    query: Sequence[float],
    k: int = 5,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Compare Brute Force, KD-Tree, and HNSW search latencies."""
    bench = store.benchmark(query=query, k=k, metric=metric)
    return {
        "bruteforceUs": bench.bruteforce_us,
        "kdtreeUs": bench.kdtree_us,
        "hnswUs": bench.hnsw_us,
        "itemCount": bench.item_count,
    }
