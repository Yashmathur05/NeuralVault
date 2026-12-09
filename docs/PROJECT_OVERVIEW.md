# NeuralVault — Project Overview

## Problem Statement

Modern AI applications rely on vector similarity search and Retrieval-Augmented Generation (RAG) to store embeddings, retrieve relevant context, and ground Large Language Model (LLM) responses. Production vector databases abstract away indexing mechanics behind managed cloud APIs, making it difficult to inspect how nearest-neighbor algorithms, distance metrics, and RAG pipelines operate end-to-end.

The original C++ project ([perryvegehan/Your-OWN-AI](https://github.com/perryvegehan/Your-OWN-AI)) demonstrated these internals in a single-file C++ server. **NeuralVault** faithfully reimplements that architecture in modular Python using FastAPI, NumPy, scikit-learn, and Ollama while preserving the original capabilities, REST API surface, and interactive workflows.

---

## Objectives

1. **Preserve Core Functionality**: Retain all capabilities of the original C++ implementation without altering or removing the original C++ source files (`main.cpp`, `httplib.h`, `index.html`).
2. **Modular Python Architecture**: Separate search algorithms, vector storage, distance metrics, RAG components, Ollama integration, and FastAPI routes into clean, testable modules.
3. **Transparent Algorithm Implementations**: Implement Brute Force, KD-Tree, and HNSW directly in Python rather than wrapping an opaque third-party ANN library.
4. **Local-First RAG**: Provide real document chunking, local embedding generation via Ollama (`nomic-embed-text`), semantic retrieval, and local LLM generation (`llama3.2`).
5. **Interactive Visualization**: Deliver a web dashboard featuring a 2D PCA semantic scatter plot, 16D query vector chart, algorithm latency comparison, HNSW layer telemetry, document management, and RAG Q&A.

---

## Project Scope

### In Scope
- In-memory 16-dimensional demo vector index preloaded with 20 categorized vectors (`cs`, `math`, `food`, `sports`).
- Brute Force, KD-Tree, and multilayer HNSW nearest-neighbor search indices.
- Cosine, Euclidean, and Manhattan distance metrics.
- Word-based overlapping text chunking and in-memory document vector indexing via HNSW (with Brute Force fallback for small collections under 10 chunks).
- FastAPI REST API with CORS support, Pydantic request validation, and static frontend serving.
- Local Ollama integration with graceful `HTTP 503` handling when Ollama is offline.
- Automated `pytest` test suite covering algorithms, distance metrics, chunking, vector/document stores, and FastAPI endpoints.

### Out of Scope
- Disk-backed persistence across server restarts (indices are in-memory by design, matching the original C++ architecture).
- Multi-tenant authentication, user accounts, or distributed clustering.
- GPU-accelerated vector quantization or SIMD C-extensions.

---

## Key Features & Technology Stack

| Layer | Technology / Component | Purpose |
|---|---|---|
| **Web Framework** | FastAPI + Pydantic + Uvicorn | REST API routing, request validation, ASGI server, static file serving |
| **Numerical Computing** | NumPy + scikit-learn | Vector distance computations (`cosine`, `euclidean`, `manhattan`) and `PCA` helper |
| **Search Algorithms** | Custom Python (`app/algorithms/`) | `BruteForce`, `KDTree`, and multilayer `HNSW` graph index |
| **Local AI / RAG** | Ollama + `httpx` | Local embeddings (`nomic-embed-text`) and text generation (`llama3.2`) |
| **Frontend Dashboard** | HTML5, CSS3, Vanilla JavaScript, HTML5 Canvas | 2D PCA scatter plot, query vector bars, algorithm benchmarks, document & RAG UI |
| **Testing** | `pytest` + FastAPI `TestClient` | Unit tests for algorithms/stores and API integration tests |
