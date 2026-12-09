# NeuralVault

**NeuralVault** is a modular Python **Vector Database & Local RAG Engine** built with **FastAPI**, **NumPy**, **scikit-learn**, **Uvicorn**, and **Ollama**.

It is a faithful Python reimplementation of the C++ VectorDB & RAG educational project ([perryvegehan/Your-OWN-AI](https://github.com/perryvegehan/Your-OWN-AI)), preserving all original search algorithms, distance metrics, 16D demo dataset, REST API endpoints, and RAG workflows while keeping the original C++ files (`main.cpp`, `httplib.h`, `index.html`) intact for reference.

---

## Key Features

| Category | Capabilities |
|---|---|
| **Search Algorithms** | **HNSW** (genuine multilayer navigable small-world graph with pruning & deletion), **KD-Tree** (axis-aligned spatial partitioning), and **Brute Force** (exact scan) |
| **Distance Metrics** | **Cosine** distance, **Euclidean** ($L_2$) distance, and **Manhattan** ($L_1$) distance |
| **Demo Dataset & PCA** | 20 preloaded 16D semantic vectors across 4 categories (`cs`, `math`, `food`, `sports`) with an interactive 2D PCA scatter plot |
| **Benchmarking & Telemetry** | Microsecond latency comparison across all 3 algorithms plus live HNSW layer/node/edge topology inspection |
| **Document Ingestion** | Overlapping word chunker (250 words / 30 overlap), `.txt`/`.md` upload or text paste, and real 768D embeddings via Ollama `nomic-embed-text` |
| **RAG Question Answering** | Semantic retrieval via HNSW (with Brute Force fallback for `< 10` chunks) + context-grounded answers via Ollama `llama3.2` |
| **REST API & Dashboard** | 14 FastAPI endpoints with CORS, Pydantic validation, graceful offline error handling, and a dark developer-dashboard UI |

---

## Architecture

```mermaid
flowchart LR
    UI["Web Dashboard (frontend/)"] <-->|"HTTP / JSON"| API["FastAPI Backend (app/api/routes.py)"]
    API --> VS["VectorStore (16D Demo Index)"]
    VS --> BF["BruteForce"]
    VS --> KDT["KDTree"]
    VS --> HNSW1["HNSW Graph"]

    API --> Chunker["Word Chunker (250 / 30)"]
    Chunker --> Ollama["OllamaService (127.0.0.1:11434)"]
    API --> DS["DocumentStore (HNSW + BF fallback)"]
    Ollama -->|"nomic-embed-text"| DS
    DS -->|"Top-K Chunks"| Gen["RAGGenerator"]
    Gen -->|"llama3.2"| Ollama
```

---

## Documentation

| Document | Description |
|---|---|
| [Project Overview](docs/PROJECT_OVERVIEW.md) | Problem statement, objectives, scope, and technology stack |
| [System Architecture](docs/SYSTEM_ARCHITECTURE.md) | Component breakdown, module responsibilities, and Mermaid data-flow diagrams |
| [Algorithms & Metrics](docs/ALGORITHMS.md) | Brute Force, KD-Tree, HNSW, distance formulas, and complexity analysis |
| [RAG Pipeline](docs/RAG_PIPELINE.md) | Chunking, Ollama embeddings, hybrid retrieval, and prompt generation |
| [API Reference](docs/API_REFERENCE.md) | Complete REST endpoint specification with request/response examples |
| [Testing & Results](docs/TESTING_AND_RESULTS.md) | Observed `pytest` suite, live Ollama checks, 9/9 algorithm/metric matrix, and limitations |
| [References](docs/REFERENCES.md) | Original repository attribution and official library documentation |

---

## Project Structure

```text
NeuralVault/
├── app/
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── brute_force.py        # Exact linear-scan k-NN
│   │   ├── kd_tree.py            # Axis-aligned binary space partitioning k-NN
│   │   └── hnsw.py               # Multilayer HNSW graph (insert, search, prune, delete, stats)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── distance_metrics.py   # Cosine, Euclidean, Manhattan metrics
│   │   ├── embeddings.py         # VectorItem, 20 demo vectors, scikit-learn PCA helper
│   │   └── vector_store.py       # Thread-safe VectorStore syncing all 3 indices
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── chunker.py            # Overlapping word-based text chunker
│   │   ├── document_store.py     # Semantic DocumentStore (HNSW + BruteForce fallback)
│   │   ├── retriever.py          # Query embedding & top-K similarity filtering
│   │   └── generator.py          # RAG prompt builder & Ollama generation
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py             # FastAPI endpoints & request schemas
│   ├── services/
│   │   ├── __init__.py
│   │   ├── ollama_service.py     # HTTPX client for Ollama REST API
│   │   └── benchmark.py          # Algorithm benchmark service
│   ├── __init__.py
│   ├── config.py                 # Environment-configurable settings
│   └── main.py                   # FastAPI application factory & Uvicorn entrypoint
├── docs/                         # Architecture, algorithms, RAG, API & test documentation
├── frontend/
│   ├── index.html                # NeuralVault dashboard (Search, Documents, Ask AI)
│   ├── style.css                 # Developer-dashboard styling
│   └── script.js                 # PCA scatter plot, query chart, API integration
├── data/                         # Local data directory (.gitkeep)
├── tests/
│   ├── test_algorithms.py        # Distance metrics, BruteForce, KDTree, HNSW tests
│   └── test_vector_store.py      # VectorStore, chunker, DocumentStore, FastAPI tests
├── main.cpp                      # Original C++ server (preserved untouched)
├── httplib.h                     # Original C++ HTTP library (preserved untouched)
├── index.html                    # Original C++ frontend (preserved untouched)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Prerequisites & Installation

### 1. Python Environment

- **Python 3.10+** (tested on Python 3.12)

Using `uv` (recommended):

```powershell
uv venv .venv --python 3.12
uv pip install -r requirements.txt
```

Or using standard `venv` and `pip`:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

*(On macOS/Linux, activate with `source .venv/bin/activate`.)*

### 2. Ollama Setup (Required for Document Embeddings & Ask AI)

1. Install Ollama from [https://ollama.com](https://ollama.com).
2. Pull the required embedding and LLM models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

3. Start the Ollama service (if not already running in the background):

```powershell
ollama serve
```

> Demo vector search, KD-Tree/HNSW/BruteForce benchmarking, 2D PCA visualization, and HNSW layer inspection all operate without Ollama. When Ollama is offline, document embedding and RAG endpoints gracefully return `HTTP 503`.

---

## Running NeuralVault

Start the backend and web dashboard:

```powershell
.venv\Scripts\python.exe -m app.main
```

Or launch directly with Uvicorn:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Open your browser at:

```text
http://localhost:8080
```

To use a custom port or Ollama endpoint, set environment variables before starting:
- `NEURALVAULT_PORT` (default `8080`)
- `NEURALVAULT_HOST` (default `0.0.0.0`)
- `OLLAMA_BASE_URL` (default `http://127.0.0.1:11434`)
- `OLLAMA_EMBED_MODEL` (default `nomic-embed-text`)
- `OLLAMA_GEN_MODEL` (default `llama3.2`)

---

## REST API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serve the NeuralVault web dashboard |
| `GET` | `/search` | k-NN vector search (`v`, `k`, `metric`, `algo`, optional `ef`) |
| `POST` | `/insert` | Insert a 16D vector with metadata and category |
| `DELETE` | `/delete/{item_id}` | Delete a demo vector by ID |
| `GET` | `/items` | List demo vectors (optional `?category=` filter) |
| `GET` | `/benchmark` | Compare Brute Force, KD-Tree, and HNSW search latencies |
| `GET` | `/hnsw-info` | Inspect HNSW layers, nodes, and undirected edges |
| `POST` | `/doc/insert` | Chunk document, embed with `nomic-embed-text`, and index |
| `GET` | `/doc/list` | List stored document chunks |
| `DELETE` | `/doc/delete/{doc_id}` | Delete a stored document chunk |
| `POST` | `/doc/search` | Retrieve top-K matching chunks by cosine similarity |
| `POST` | `/doc/ask` | Run full RAG pipeline (`nomic-embed-text` → retrieval → `llama3.2`) |
| `GET` | `/status` | Ollama availability, models, and store counts |
| `GET` | `/stats` | Demo index count, dimensions, supported algorithms and metrics |

See [API_REFERENCE.md](docs/API_REFERENCE.md) for full schemas and examples.

---

## Testing

Run the automated test suite:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

See [TESTING_AND_RESULTS.md](docs/TESTING_AND_RESULTS.md) for observed `pytest`, live Ollama, and endpoint test results.

---

## Known Limitations

- **In-memory storage**: Demo vectors and indexed document chunks are stored in memory and reset on server restart (matching the original C++ design).
- **Automated browser UI testing**: Automated Chrome DevTools testing was blocked by missing remote-debugging configuration in the test environment; live browser interaction should be verified manually at `http://localhost:8080`.
- **Single-dimension document index**: `DocumentStore` fixes its vector dimension from the first embedded chunk (`768` for `nomic-embed-text`); switching embedding models requires clearing documents or restarting the server.

---

## Attribution & License

- **Original C++ Project**: [perryvegehan/Your-OWN-AI](https://github.com/perryvegehan/Your-OWN-AI)
- This repository is a Python reimplementation preserving the original design, demo dataset, algorithms, and API surface while leaving `main.cpp`, `httplib.h`, and root `index.html` intact.
- Released under the **MIT License** in accordance with the original project.
