"""Unit tests for distance metrics and search algorithms (BruteForce, KDTree, HNSW)."""

from __future__ import annotations

import math

import pytest

from app.algorithms.brute_force import BruteForce
from app.algorithms.hnsw import HNSW
from app.algorithms.kd_tree import KDTree
from app.core.distance_metrics import cosine, euclidean, get_dist_fn, manhattan
from app.core.embeddings import DEMO_VECTORS, VectorItem


def _demo_items() -> list[VectorItem]:
    return [
        VectorItem(id=idx + 1, metadata=meta, category=cat, emb=list(emb))
        for idx, (meta, cat, emb) in enumerate(DEMO_VECTORS)
    ]


def test_distance_metrics() -> None:
    a = [1.0, 0.0, 0.0]
    b = [0.0, 1.0, 0.0]
    assert math.isclose(euclidean(a, b), math.sqrt(2.0), rel_tol=1e-6)
    assert math.isclose(manhattan(a, b), 2.0, rel_tol=1e-6)
    assert math.isclose(cosine(a, b), 1.0, rel_tol=1e-6)
    assert math.isclose(cosine(a, a), 0.0, abs_tol=1e-6)
    assert cosine([0.0, 0.0], a) == 1.0
    assert get_dist_fn("cosine") is cosine
    assert get_dist_fn("manhattan") is manhattan
    assert get_dist_fn("euclidean") is euclidean


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "manhattan"])
def test_brute_force_and_kdtree_and_hnsw_on_demo_vectors(metric: str) -> None:
    items = _demo_items()
    dist_fn = get_dist_fn(metric)

    bf = BruteForce()
    kdt = KDTree(dims=16)
    hnsw = HNSW(m=8, ef_construction=100, ef_search=50, seed=42)

    for item in items:
        bf.insert(item)
        kdt.insert(item)
        hnsw.insert(item, dist_fn)

    # Query near CS cluster
    query = [0.89, 0.84, 0.75, 0.72] + [0.1] * 12

    bf_res = bf.knn(query, k=5, dist_fn=dist_fn)
    kd_res = kdt.knn(query, k=5, dist_fn=dist_fn)
    hnsw_res = hnsw.knn(query, k=5, dist_fn=dist_fn)

    assert len(bf_res) == 5
    assert len(kd_res) == 5
    assert len(hnsw_res) == 5

    # Brute force top-5 must all be CS items (IDs 1..5)
    bf_ids = {item_id for _, item_id in bf_res}
    assert bf_ids == {1, 2, 3, 4, 5}

    # For Euclidean & Manhattan, KD-Tree pruning is exact
    if metric in ("euclidean", "manhattan"):
        assert [item_id for _, item_id in kd_res] == [item_id for _, item_id in bf_res]

    # HNSW must find high-recall matches in CS cluster
    hnsw_ids = {item_id for _, item_id in hnsw_res}
    assert len(hnsw_ids & bf_ids) >= 4


def test_hnsw_multilayer_graph_stats_and_deletion() -> None:
    items = _demo_items()
    hnsw = HNSW(m=4, ef_construction=64, ef_search=32, seed=42)
    for item in items:
        hnsw.insert(item, cosine)

    info = hnsw.get_info()
    assert info["nodeCount"] == 20
    assert info["topLayer"] >= 0
    assert info["nodesPerLayer"][0] == 20
    assert sum(info["edgesPerLayer"]) > 0
    assert len(info["nodes"]) == 20
    assert len(info["edges"]) == sum(info["edgesPerLayer"])

    # Remove entry point and verify graph remains searchable
    old_ep = hnsw.entry_pt
    assert hnsw.remove(old_ep) is True
    assert hnsw.remove(old_ep) is False
    assert len(hnsw) == 19
    assert hnsw.entry_pt != old_ep

    res = hnsw.knn(items[1].emb, k=3, dist_fn=cosine)
    assert len(res) == 3
    assert all(nid != old_ep for _, nid in res)
