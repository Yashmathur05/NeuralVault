"""Semantic retriever connecting Ollama query embeddings to DocumentStore."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import DOC_MAX_DISTANCE
from app.rag.document_store import DocItem, DocumentStore
from app.services.ollama_service import OllamaService


@dataclass
class RetrievedChunk:
    """A document chunk retrieved for a query along with its cosine distance."""

    id: int
    title: str
    text: str
    distance: float


class Retriever:
    """Embeds queries via Ollama and retrieves matching document chunks."""

    def __init__(self, doc_store: DocumentStore, ollama: OllamaService) -> None:
        self.doc_store = doc_store
        self.ollama = ollama

    def retrieve(
        self,
        question: str,
        k: int = 3,
        max_dist: float = DOC_MAX_DISTANCE,
    ) -> tuple[bool, list[RetrievedChunk], str | None]:
        """Embed the question and search DocumentStore.

        Returns (ok, chunks, error_message).
        """
        q_emb = self.ollama.embed(question)
        if not q_emb:
            return False, [], "Ollama unavailable"

        raw_hits = self.doc_store.search(q_emb, k=max(1, k), max_dist=max_dist)
        chunks = [
            RetrievedChunk(
                id=doc.id,
                title=doc.title,
                text=doc.text,
                distance=dist,
            )
            for dist, doc in raw_hits
        ]
        return True, chunks, None
