"""Distance metric implementations for vector similarity search."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

VectorLike = Sequence[float] | np.ndarray
DistFn = Callable[[VectorLike, VectorLike], float]

VALID_METRICS: tuple[str, ...] = ("euclidean", "cosine", "manhattan")


def euclidean(a: VectorLike, b: VectorLike) -> float:
    """Compute Euclidean (L2) distance between two vectors."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    diff = va - vb
    return float(np.sqrt(np.dot(diff, diff)))


def cosine(a: VectorLike, b: VectorLike) -> float:
    """Compute Cosine distance (1 - cosine similarity) between two vectors."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.dot(va, va))
    nb = float(np.dot(vb, vb))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    dot = float(np.dot(va, vb))
    sim = dot / (np.sqrt(na) * np.sqrt(nb))
    # Guard against tiny floating point overshoot above 1.0 or below -1.0
    sim = max(-1.0, min(1.0, sim))
    return float(1.0 - sim)


def manhattan(a: VectorLike, b: VectorLike) -> float:
    """Compute Manhattan (L1) distance between two vectors."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    return float(np.sum(np.abs(va - vb)))


_METRIC_MAP: dict[str, DistFn] = {
    "cosine": cosine,
    "manhattan": manhattan,
    "euclidean": euclidean,
}


def get_dist_fn(metric: str) -> DistFn:
    """Return the distance function for the requested metric name."""
    return _METRIC_MAP.get(metric.lower(), euclidean)
