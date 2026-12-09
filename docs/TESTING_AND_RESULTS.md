# NeuralVault — Testing & Verification Results

This document records only directly executed tests and observed outputs from the project test suite, live Ollama checks, and HTTP endpoint verification.

---

## 1. Automated Unit & API Test Suite (`pytest`)

**Command:**
```powershell
.venv\Scripts\python.exe -m pytest -v
```

**Observed Result:** `9 passed` (exit code `0`)

| Test Case | Scope Verified | Status |
|---|---|---|
| `tests/test_algorithms.py::test_distance_metrics` | `euclidean`, `manhattan`, `cosine`, zero-vector guard, `get_dist_fn` | PASSED |
| `tests/test_algorithms.py::test_brute_force_and_kdtree_and_hnsw_on_demo_vectors[cosine]` | All 3 algorithms on 20 demo vectors (`cosine`) | PASSED |
| `tests/test_algorithms.py::test_brute_force_and_kdtree_and_hnsw_on_demo_vectors[euclidean]` | Exact KD-Tree parity + Brute Force + HNSW (`euclidean`) | PASSED |
| `tests/test_algorithms.py::test_brute_force_and_kdtree_and_hnsw_on_demo_vectors[manhattan]` | Exact KD-Tree parity + Brute Force + HNSW (`manhattan`) | PASSED |
| `tests/test_algorithms.py::test_hnsw_multilayer_graph_stats_and_deletion` | HNSW layer stats (`nodesPerLayer`, `edgesPerLayer`) & entry-point deletion | PASSED |
| `tests/test_vector_store.py::test_vector_store_crud_search_and_benchmark` | `VectorStore` insert, get, search, benchmark, delete | PASSED |
| `tests/test_vector_store.py::test_chunker_and_document_store` | 250-word / 30-overlap chunking + `DocumentStore` insert/search/delete | PASSED |
| `tests/test_vector_store.py::test_fastapi_endpoints_end_to_end` | FastAPI `TestClient` across all routes + static assets + validation (with `MockOllamaService`) | PASSED |
| `tests/test_vector_store.py::test_fastapi_handles_ollama_offline_gracefully` | HTTP `503` error handling when Ollama is offline | PASSED |

---

## 2. Live Ollama Integration Results

Verified directly against local Ollama (`http://127.0.0.1:11434`) with `nomic-embed-text:latest` and `llama3.2:latest`:

- **Model Discovery (`OllamaService.list_models`)**: `['llama3.2:latest', 'nomic-embed-text:latest']`
- **Real Embeddings (`nomic-embed-text`)**:
  - Generated **768-dimensional** float vectors.
  - Observed cosine distances: `cosine(related) = 0.5337` vs `cosine(unrelated) = 0.7230`.
- **Real Generation (`llama3.2`)**:
  - `OllamaService.generate("Reply with exactly the single word: READY")` returned `ok=True`, `'READY'`.

---

## 3. Live End-to-End FastAPI & 9/9 Algorithm/Metric Matrix

Executed against a live `uvicorn app.main:app` process (`http://127.0.0.1:8088`):

### Search Algorithm × Distance Metric Combinations (9/9 Passed)

| Algorithm | Metric | Observed Latency | Top-1 Match (`k=5`) |
|---|---|---|---|
| `bruteforce` | `cosine` | `212 us` | `Binary Search Tree: O(log n) sea` (`0.0010`) |
| `bruteforce` | `euclidean` | `130 us` | `Binary Search Tree: O(log n) sea` (`0.0721`) |
| `bruteforce` | `manhattan` | `111 us` | `Binary Search Tree: O(log n) sea` (`0.2400`) |
| `kdtree` | `cosine` | `63 us` | `Binary Search Tree: O(log n) sea` (`0.0010`) |
| `kdtree` | `euclidean` | `76 us` | `Binary Search Tree: O(log n) sea` (`0.0721`) |
| `kdtree` | `manhattan` | `95 us` | `Binary Search Tree: O(log n) sea` (`0.2400`) |
| `hnsw` | `cosine` | `137 us` | `Binary Search Tree: O(log n) sea` (`0.0010`) |
| `hnsw` | `euclidean` | `104 us` | `Binary Search Tree: O(log n) sea` (`0.0721`) |
| `hnsw` | `manhattan` | `127 us` | `Binary Search Tree: O(log n) sea` (`0.2400`) |

### Additional Live API Checks Passed
- `GET /`, `GET /static/style.css`, `GET /static/script.js` → `200 OK`
- `GET /status` (`ollamaAvailable: True`, `demoCount: 20`, `demoDims: 16`) & `GET /stats` → `200 OK`
- `POST /insert` (`id=21`, 21 items) → `DELETE /delete/21` (`ok=True`, 20 items)
- `GET /benchmark` across `cosine`, `euclidean`, `manhattan` (`itemCount: 20`)
- `GET /hnsw-info` (`nodeCount=20`, `topLayer=1`, `nodesPerLayer=[20, 4]`)
- Startup check via `.venv\Scripts\python.exe -m app.main` (using `NEURALVAULT_PORT=8091`) → `GET /status` `200 OK`

---

## 4. Document Insertion & Live RAG Test Results

1. **Multi-Chunk Ingestion (`POST /doc/insert`)**:
   - Submitted a 414-word document (`"Orion-7 Protocol"` containing specific values: TCP port `9472`, encryption `ChaCha20-Poly1305`, heartbeat `17 seconds`).
   - Returned `{'ids': [1, 2], 'chunks': 2, 'dims': 768}`.
   - `GET /doc/list` returned 2 chunks.
2. **Semantic Retrieval (`POST /doc/search`)**:
   - Retrieved both chunks (`"Orion-7 Protocol [1/2]"` at distance `0.264`, `"Orion-7 Protocol [2/2]"` at distance `0.3827`).
3. **Context-Grounded LLM Answer (`POST /doc/ask`)**:
   - `llama3.2` received the 2 retrieved chunks and answered:
     > *"The exact TCP port used by Project Orion-7 is 9472. The encryption algorithm used by Project Orion-7 is ChaCha20-Poly1305. The heartbeat interval of Project Orion-7 is 17 seconds."*
4. **Cleanup (`DELETE /doc/delete/{id}`)**:
   - Deleted chunks `1` and `2` (`ok=True`), restoring `GET /doc/list` to `[]`.

---

## 5. Frontend Verification & Known Limitations

- **Frontend HTTP Delivery**: Verified `GET /`, `GET /static/style.css`, and `GET /static/script.js` return `200 OK` with expected HTML/CSS/JS payloads via both `TestClient` and live `uvicorn`.
- **Browser Automation Status**: Automated Chrome DevTools browser testing was attempted but could not execute because Chrome remote debugging (`DevToolsActivePort`) was not enabled in the environment. Interactive DOM clicks, canvas drawing, and typewriter rendering inside a live browser window have not been verified by automated browser tooling; manual inspection in a local browser at `http://localhost:8080` is recommended after startup.
- **Known Limitations**:
  - Storage is in-memory only (all inserted demo vectors and document chunks reset when the server restarts).
  - `compute_pca_2d` in `app/core/embeddings.py` is not exercised by a dedicated unit test; the dashboard computes 2D PCA projections in `frontend/script.js`.
  - Default port `8080` requires no other process listening on `8080` (configurable via `NEURALVAULT_PORT`).
