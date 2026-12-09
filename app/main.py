"""FastAPI application entrypoint for NeuralVault."""

from __future__ import annotations

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import AppState, build_router
from app.config import DEMO_DIMS, FRONTEND_DIR, HOST, PORT
from app.core.vector_store import VectorStore, load_demo_vectors
from app.rag.document_store import DocumentStore
from app.rag.generator import RAGGenerator
from app.rag.retriever import Retriever
from app.services.ollama_service import OllamaService


def create_app(
    ollama_service: OllamaService | None = None,
    load_demo: bool = True,
) -> FastAPI:
    """Create and configure the NeuralVault FastAPI application."""
    vector_store = VectorStore(dims=DEMO_DIMS)
    if load_demo:
        load_demo_vectors(vector_store)

    doc_store = DocumentStore()
    ollama = ollama_service or OllamaService()
    retriever = Retriever(doc_store=doc_store, ollama=ollama)
    generator = RAGGenerator(ollama=ollama)

    state = AppState(
        vector_store=vector_store,
        doc_store=doc_store,
        ollama=ollama,
        retriever=retriever,
        generator=generator,
    )

    app = FastAPI(
        title="NeuralVault",
        description="Vector Database & RAG Engine with HNSW, KD-Tree, and Brute Force",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": "invalid request body", "detail": exc.errors()},
        )

    app.include_router(build_router(state))
    app.state.nv = state

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    return app


app = create_app()


if __name__ == "__main__":
    print("=== NeuralVault Engine ===")
    print(f"http://localhost:{PORT}")
    print(
        f"{app.state.nv.vector_store.size()} demo vectors | "
        f"{DEMO_DIMS} dims | HNSW + KD-Tree + Brute Force"
    )
    ollama_up = app.state.nv.ollama.is_available()
    print(f"Ollama: {'ONLINE' if ollama_up else 'OFFLINE (install from https://ollama.com)'}")
    if ollama_up:
        print(
            f"  embed model: {app.state.nv.ollama.embed_model}  "
            f"gen model: {app.state.nv.ollama.gen_model}"
        )
    uvicorn.run(app, host=HOST, port=PORT)
