"""REST API endpoints for NeuralVault vector search and RAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import CHUNK_OVERLAP_WORDS, CHUNK_WORDS, DEMO_DIMS, FRONTEND_DIR
from app.core.vector_store import VectorStore
from app.rag.chunker import chunk_text
from app.rag.document_store import DocumentStore
from app.rag.generator import RAGGenerator
from app.rag.retriever import Retriever
from app.services.benchmark import run_algorithm_benchmark
from app.services.ollama_service import OllamaService


class InsertVectorRequest(BaseModel):
    metadata: str = Field(..., min_length=1)
    category: str = Field(default="default")
    embedding: list[float]


class InsertDocRequest(BaseModel):
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class DocQueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=3, ge=1, le=20)


@dataclass
class AppState:
    """Shared container for database, RAG, and Ollama service instances."""

    vector_store: VectorStore
    doc_store: DocumentStore
    ollama: OllamaService
    retriever: Retriever
    generator: RAGGenerator


def _parse_vector_param(raw: str, expected_dims: int) -> list[float] | None:
    if not raw or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    try:
        vec = [float(p) for p in parts]
    except ValueError:
        return None
    if len(vec) != expected_dims:
        return None
    return vec


def build_router(state: AppState) -> APIRouter:
    """Create the FastAPI router bound to the provided AppState."""
    router = APIRouter()

    @router.get("/", include_in_schema=False)
    def serve_index() -> Any:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            return JSONResponse(status_code=404, content={"error": "frontend not found"})
        return FileResponse(index_path, media_type="text/html")

    @router.get("/search")
    def search_vectors(
        v: str = Query(default=""),
        k: int = Query(default=5, ge=1, le=100),
        metric: str = Query(default="cosine"),
        algo: str = Query(default="hnsw"),
        ef: int | None = Query(default=None, ge=1, le=500),
    ) -> JSONResponse:
        query = _parse_vector_param(v, state.vector_store.dims)
        if query is None:
            return JSONResponse(
                status_code=400,
                content={"error": f"need {state.vector_store.dims}D vector"},
            )

        out = state.vector_store.search(
            query=query,
            k=k,
            metric=metric,
            algo=algo,
            ef_search=ef,
        )
        return JSONResponse(
            content={
                "results": [
                    {
                        "id": h.id,
                        "metadata": h.metadata,
                        "category": h.category,
                        "distance": round(h.distance, 6),
                        "embedding": [round(x, 4) for x in h.embedding],
                    }
                    for h in out.hits
                ],
                "latencyUs": out.latency_us,
                "algo": out.algo,
                "metric": out.metric,
            }
        )

    @router.post("/insert")
    def insert_vector(payload: InsertVectorRequest) -> JSONResponse:
        meta = payload.metadata.strip()
        cat = payload.category.strip() or "default"
        if not meta or len(payload.embedding) != state.vector_store.dims:
            return JSONResponse(status_code=400, content={"error": "invalid body"})

        item_id = state.vector_store.insert(
            metadata=meta,
            category=cat,
            embedding=payload.embedding,
            metric="cosine",
        )
        return JSONResponse(content={"id": item_id})

    @router.delete("/delete/{item_id}")
    def delete_vector(item_id: int) -> JSONResponse:
        ok = state.vector_store.remove(item_id)
        return JSONResponse(content={"ok": ok})

    @router.get("/items")
    def list_items(category: str | None = Query(default=None)) -> JSONResponse:
        items = state.vector_store.all(category=category)
        return JSONResponse(
            content=[
                {
                    "id": item.id,
                    "metadata": item.metadata,
                    "category": item.category,
                    "embedding": [round(x, 4) for x in item.emb],
                }
                for item in items
            ]
        )

    @router.get("/benchmark")
    def benchmark_algos(
        v: str = Query(default=""),
        k: int = Query(default=5, ge=1, le=100),
        metric: str = Query(default="cosine"),
    ) -> JSONResponse:
        query = _parse_vector_param(v, state.vector_store.dims)
        if query is None:
            return JSONResponse(
                status_code=400,
                content={"error": f"need {state.vector_store.dims}D vector"},
            )
        result = run_algorithm_benchmark(
            state.vector_store, query=query, k=k, metric=metric
        )
        return JSONResponse(content=result)

    @router.get("/hnsw-info")
    def hnsw_info() -> JSONResponse:
        return JSONResponse(content=state.vector_store.hnsw_info())

    @router.post("/doc/insert")
    def insert_document(payload: InsertDocRequest) -> JSONResponse:
        title = payload.title.strip()
        text = payload.text.strip()
        if not title or not text:
            return JSONResponse(
                status_code=400, content={"error": "need title and text"}
            )

        chunks = chunk_text(
            text, chunk_words=CHUNK_WORDS, overlap_words=CHUNK_OVERLAP_WORDS
        )
        if not chunks:
            return JSONResponse(
                status_code=400, content={"error": "need title and text"}
            )

        embedded_chunks: list[tuple[str, str, list[float]]] = []
        for idx, chunk in enumerate(chunks):
            emb = state.ollama.embed(chunk)
            if not emb:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": (
                            "Ollama unavailable. Install from https://ollama.com then run: "
                            f"ollama pull {state.ollama.embed_model} && ollama pull {state.ollama.gen_model}"
                        )
                    },
                )
            chunk_title = (
                f"{title} [{idx + 1}/{len(chunks)}]" if len(chunks) > 1 else title
            )
            embedded_chunks.append((chunk_title, chunk, emb))

        ids: list[int] = []
        try:
            for chunk_title, chunk, emb in embedded_chunks:
                ids.append(state.doc_store.insert(chunk_title, chunk, emb))
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})

        return JSONResponse(
            content={
                "ids": ids,
                "chunks": len(chunks),
                "dims": state.doc_store.get_dims(),
            }
        )

    @router.delete("/doc/delete/{doc_id}")
    def delete_document(doc_id: int) -> JSONResponse:
        ok = state.doc_store.remove(doc_id)
        return JSONResponse(content={"ok": ok})

    @router.get("/doc/list")
    def list_documents() -> JSONResponse:
        docs = state.doc_store.all()
        payload = []
        for doc in docs:
            preview = doc.text[:120] + ("…" if len(doc.text) > 120 else "")
            payload.append(
                {
                    "id": doc.id,
                    "title": doc.title,
                    "preview": preview,
                    "words": len(doc.text.split()),
                }
            )
        return JSONResponse(content=payload)

    @router.post("/doc/search")
    def search_documents(payload: DocQueryRequest) -> JSONResponse:
        question = payload.question.strip()
        if not question:
            return JSONResponse(status_code=400, content={"error": "need question"})

        ok, hits, err = state.retriever.retrieve(question=question, k=payload.k)
        if not ok:
            return JSONResponse(
                status_code=503, content={"error": err or "Ollama unavailable"}
            )

        return JSONResponse(
            content={
                "contexts": [
                    {
                        "id": h.id,
                        "title": h.title,
                        "text": h.text,
                        "distance": round(h.distance, 4),
                    }
                    for h in hits
                ]
            }
        )

    @router.post("/doc/ask")
    def ask_ai(payload: DocQueryRequest) -> JSONResponse:
        question = payload.question.strip()
        if not question:
            return JSONResponse(status_code=400, content={"error": "need question"})

        ok, hits, err = state.retriever.retrieve(question=question, k=payload.k)
        if not ok:
            return JSONResponse(
                status_code=503, content={"error": err or "Ollama unavailable"}
            )

        gen_ok, answer = state.generator.generate_answer(question=question, contexts=hits)
        if not gen_ok and not answer.startswith("ERROR:"):
            answer = f"ERROR: {answer}"

        return JSONResponse(
            content={
                "answer": answer,
                "model": state.ollama.gen_model,
                "contexts": [
                    {
                        "id": h.id,
                        "title": h.title,
                        "text": h.text,
                        "distance": round(h.distance, 4),
                    }
                    for h in hits
                ],
                "docCount": state.doc_store.size(),
            }
        )

    @router.get("/status")
    def get_status(request: Request) -> JSONResponse:
        up = state.ollama.is_available()
        models = state.ollama.list_models() if up else []
        return JSONResponse(
            content={
                "ollamaAvailable": up,
                "availableModels": models,
                "embedModel": state.ollama.embed_model,
                "genModel": state.ollama.gen_model,
                "docCount": state.doc_store.size(),
                "docDims": state.doc_store.get_dims(),
                "demoDims": DEMO_DIMS,
                "demoCount": state.vector_store.size(),
            }
        )

    @router.get("/stats")
    def get_stats() -> JSONResponse:
        return JSONResponse(
            content={
                "count": state.vector_store.size(),
                "dims": state.vector_store.dims,
                "algorithms": ["bruteforce", "kdtree", "hnsw"],
                "metrics": ["euclidean", "cosine", "manhattan"],
            }
        )

    return router
