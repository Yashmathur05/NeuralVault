"""Document store backed by HNSW and Brute Force fallback over Ollama embeddings."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Sequence

from app.algorithms.brute_force import BruteForce
from app.algorithms.hnsw import HNSW
from app.config import DOC_MAX_DISTANCE, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH, HNSW_M, HNSW_SEED
from app.core.distance_metrics import cosine
from app.core.embeddings import VectorItem


@dataclass
class DocItem:
    """Represents a stored document chunk and its embedding."""

    id: int
    title: str
    text: str
    emb: list[float]


class DocumentStore:
    """Thread-safe semantic document store using HNSW over Ollama embeddings."""

    def __init__(
        self,
        m: int = HNSW_M,
        ef_construction: int = HNSW_EF_CONSTRUCTION,
        ef_search: int = HNSW_EF_SEARCH,
    ) -> None:
        self._store: dict[int, DocItem] = {}
        self._hnsw = HNSW(
            m=m,
            ef_construction=ef_construction,
            ef_search=ef_search,
            seed=HNSW_SEED,
        )
        self._bf = BruteForce()
        self._lock = threading.RLock()
        self._next_id: int = 1
        self._dims: int = 0

    def insert(self, title: str, text: str, embedding: Sequence[float]) -> int:
        """Insert a document chunk with its pre-computed embedding."""
        if not embedding:
            raise ValueError("Document embedding must not be empty")
        with self._lock:
            if self._dims == 0:
                self._dims = len(embedding)
            elif len(embedding) != self._dims:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._dims}, got {len(embedding)}"
                )
            item = DocItem(
                id=self._next_id,
                title=title,
                text=text,
                emb=[float(x) for x in embedding],
            )
            self._next_id += 1
            self._store[item.id] = item
            vi = VectorItem(id=item.id, metadata=title, category="doc", emb=item.emb)
            self._hnsw.insert(vi, cosine)
            self._bf.insert(vi)
            return item.id

    def search(
        self,
        query_embedding: Sequence[float],
        k: int = 3,
        max_dist: float = DOC_MAX_DISTANCE,
    ) -> list[tuple[float, DocItem]]:
        """Retrieve top-k semantically similar document chunks within max_dist."""
        with self._lock:
            if not self._store:
                return []
            if len(self._store) < 10:
                raw = self._bf.knn(query_embedding, k, cosine)
            else:
                raw = self._hnsw.knn(query_embedding, k, cosine)
            hits: list[tuple[float, DocItem]] = []
            for dist, doc_id in raw:
                doc = self._store.get(doc_id)
                if doc is not None and dist <= max_dist:
                    hits.append((float(dist), doc))
            return hits

    def remove(self, doc_id: int) -> bool:
        """Remove a document chunk by ID."""
        with self._lock:
            if doc_id not in self._store:
                return False
            del self._store[doc_id]
            self._hnsw.remove(doc_id)
            self._bf.remove(doc_id)
            if not self._store:
                self._dims = 0
            return True

    def all(self) -> list[DocItem]:
        """Return all stored document chunks ordered by ID."""
        with self._lock:
            items = list(self._store.values())
            items.sort(key=lambda d: d.id)
            return items

    def size(self) -> int:
        """Return number of stored document chunks."""
        with self._lock:
            return len(self._store)

    def get_dims(self) -> int:
        """Return embedding dimensionality (0 if no documents stored yet)."""
        with self._lock:
            return self._dims
