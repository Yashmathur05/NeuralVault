"""Tests for VectorStore, chunking, DocumentStore, and FastAPI REST endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.vector_store import VectorStore, load_demo_vectors
from app.main import create_app
from app.rag.chunker import chunk_text
from app.rag.document_store import DocumentStore


class MockOllamaService:
    """Deterministic local stub mimicking OllamaService for offline API tests."""

    def __init__(self, available: bool = True) -> None:
        self.available = available
        self.embed_model = "nomic-embed-text"
        self.gen_model = "llama3.2"

    def is_available(self) -> bool:
        return self.available

    def list_models(self) -> list[str]:
        return [self.embed_model, self.gen_model] if self.available else []

    def embed(self, text: str) -> list[float]:
        if not self.available:
            return []
        t = text.lower()
        return [
            1.0 if "neural" in t or "hnsw" in t else 0.1,
            1.0 if "python" in t or "fastapi" in t else 0.1,
            1.0 if "database" in t or "vector" in t else 0.1,
            0.2,
        ]

    def generate(self, prompt: str) -> tuple[bool, str]:
        if not self.available:
            return False, "ERROR: Ollama unavailable. Run: ollama serve"
        return True, "HNSW uses multilayer navigable small-world graphs for fast search."


def test_vector_store_crud_search_and_benchmark() -> None:
    store = VectorStore(dims=16)
    load_demo_vectors(store)
    assert store.size() == 20

    new_id = store.insert(
        metadata="Trie: prefix tree for fast autocomplete",
        category="cs",
        embedding=[0.90, 0.86, 0.79, 0.75] + [0.08] * 12,
    )
    assert store.size() == 21
    assert store.get(new_id) is not None

    res = store.search(
        query=[0.90, 0.86, 0.79, 0.75] + [0.08] * 12,
        k=3,
        metric="cosine",
        algo="hnsw",
    )
    assert res.hits[0].id == new_id

    bench = store.benchmark(
        query=[0.90, 0.86, 0.79, 0.75] + [0.08] * 12,
        k=5,
        metric="euclidean",
    )
    assert bench.item_count == 21
    assert bench.bruteforce_us >= 1
    assert bench.kdtree_us >= 1
    assert bench.hnsw_us >= 1

    assert store.remove(new_id) is True
    assert store.size() == 20
    assert store.remove(new_id) is False


def test_chunker_and_document_store() -> None:
    words = [f"word{i}" for i in range(520)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_words=250, overlap_words=30)
    assert len(chunks) == 3
    # Overlap check between chunk 0 and chunk 1
    c0_words = chunks[0].split()
    c1_words = chunks[1].split()
    assert c0_words[-30:] == c1_words[:30]

    doc_store = DocumentStore()
    doc_id = doc_store.insert("Doc A", "Neural vector search", [1.0, 0.0, 0.0])
    assert doc_store.size() == 1
    assert doc_store.get_dims() == 3
    hits = doc_store.search([0.99, 0.01, 0.0], k=1)
    assert len(hits) == 1
    assert hits[0][1].id == doc_id
    assert doc_store.remove(doc_id) is True
    assert doc_store.size() == 0


def test_fastapi_endpoints_end_to_end() -> None:
    app = create_app(ollama_service=MockOllamaService(available=True), load_demo=True)
    client = TestClient(app)

    # Root HTML
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "NeuralVault" in r_root.text

    # Stats & items
    r_stats = client.get("/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["count"] == 20
    assert r_stats.json()["dims"] == 16

    r_items = client.get("/items")
    assert r_items.status_code == 200
    assert len(r_items.json()) == 20

    # Search & benchmark & hnsw-info
    vec_str = ",".join(["0.88", "0.82", "0.78", "0.74"] + ["0.1"] * 12)
    r_search = client.get(f"/search?v={vec_str}&k=3&metric=cosine&algo=hnsw")
    assert r_search.status_code == 200
    assert len(r_search.json()["results"]) == 3

    r_bench = client.get(f"/benchmark?v={vec_str}&k=5&metric=euclidean")
    assert r_bench.status_code == 200
    assert r_bench.json()["itemCount"] == 20

    r_hnsw = client.get("/hnsw-info")
    assert r_hnsw.status_code == 200
    assert r_hnsw.json()["nodeCount"] == 20

    # Insert & delete vector
    r_ins = client.post(
        "/insert",
        json={
            "metadata": "Red-Black Tree",
            "category": "cs",
            "embedding": [0.9] * 4 + [0.1] * 12,
        },
    )
    assert r_ins.status_code == 200
    ins_id = r_ins.json()["id"]
    r_del = client.delete(f"/delete/{ins_id}")
    assert r_del.status_code == 200
    assert r_del.json()["ok"] is True

    # Document RAG flow
    r_doc_ins = client.post(
        "/doc/insert",
        json={"title": "HNSW Notes", "text": "HNSW vector database search in Python."},
    )
    assert r_doc_ins.status_code == 200
    assert r_doc_ins.json()["chunks"] == 1
    assert r_doc_ins.json()["dims"] == 4

    r_doc_list = client.get("/doc/list")
    assert r_doc_list.status_code == 200
    assert len(r_doc_list.json()) == 1

    r_doc_search = client.post("/doc/search", json={"question": "How does HNSW work?", "k": 2})
    assert r_doc_search.status_code == 200
    assert len(r_doc_search.json()["contexts"]) == 1

    r_doc_ask = client.post("/doc/ask", json={"question": "What is HNSW?", "k": 2})
    assert r_doc_ask.status_code == 200
    assert "HNSW" in r_doc_ask.json()["answer"]
    assert len(r_doc_ask.json()["contexts"]) == 1

    doc_id = r_doc_ins.json()["ids"][0]
    r_doc_del = client.delete(f"/doc/delete/{doc_id}")
    assert r_doc_del.status_code == 200
    assert r_doc_del.json()["ok"] is True

    # Status
    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert r_status.json()["ollamaAvailable"] is True


def test_fastapi_handles_ollama_offline_gracefully() -> None:
    app = create_app(ollama_service=MockOllamaService(available=False), load_demo=True)
    client = TestClient(app)

    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert r_status.json()["ollamaAvailable"] is False

    r_doc_ins = client.post(
        "/doc/insert",
        json={"title": "Test", "text": "Some content"},
    )
    assert r_doc_ins.status_code == 503
    assert "error" in r_doc_ins.json()

    r_doc_ask = client.post(
        "/doc/ask",
        json={"question": "What is this?", "k": 3},
    )
    assert r_doc_ask.status_code == 503
    assert "error" in r_doc_ask.json()
