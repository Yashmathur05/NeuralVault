# NeuralVault — System Architecture

## Architectural Overview

NeuralVault separates the application into five cohesive layers:

1. **Presentation Layer (`frontend/`)**: Single-page dashboard (`index.html`, `style.css`, `script.js`) served by FastAPI, rendering a 2D PCA scatter plot and interacting with the REST API over HTTP/JSON.
2. **API Layer (`app/api/routes.py`, `app/main.py`)**: FastAPI router, Pydantic request schemas, CORS middleware, validation error handling, and shared `AppState`.
3. **Core Vector Engine (`app/core/`, `app/algorithms/`)**: Thread-safe `VectorStore` coordinating `BruteForce`, `KDTree`, and `HNSW` indices with `cosine`, `euclidean`, and `manhattan` distance metrics.
4. **RAG Subsystem (`app/rag/`)**: Overlapping word `chunk_text`, `DocumentStore` (HNSW + BruteForce fallback), `Retriever`, and `RAGGenerator`.
5. **External Service Integration (`app/services/`)**: `OllamaService` HTTP client targeting local Ollama (`/api/tags`, `/api/embeddings`, `/api/generate`) and `benchmark.py` latency comparison helper.

---

## Architecture Diagram

```mermaid
flowchart TB
    User["Browser Dashboard (frontend/index.html + script.js)"]
    API["FastAPI Server (app/main.py + app/api/routes.py)"]

    subgraph Core["Vector Index Engine"]
        VS["VectorStore (RLock, 16D Demo Index)"]
        BF["BruteForce"]
        KDT["KDTree"]
        HNSW1["HNSW Graph"]
        Metrics["Distance Metrics (Cosine, Euclidean, Manhattan)"]
    end

    subgraph RAG["Document & RAG Pipeline"]
        Chunker["chunk_text (250 words, 30 overlap)"]
        DS["DocumentStore (HNSW + BF fallback)"]
        Ret["Retriever"]
        Gen["RAGGenerator"]
    end

    Ollama["Local Ollama Server (127.0.0.1:11434)"]
    EmbedModel["nomic-embed-text (Embeddings)"]
    GenModel["llama3.2 (Text Generation)"]

    User <-->|"HTTP / JSON"| API
    API --> VS
    VS --> BF
    VS --> KDT
    VS --> HNSW1
    BF --> Metrics
    KDT --> Metrics
    HNSW1 --> Metrics

    API --> Chunker
    Chunker --> Ret
    API --> DS
    API --> Ret
    API --> Gen
    Ret --> DS
    Ret --> Ollama
    Gen --> Ollama
    Ollama --> EmbedModel
    Ollama --> GenModel
```

---

## Component Descriptions

| Module | Primary Symbol(s) | Responsibility |
|---|---|---|
| `app/config.py` | Configuration constants | Environment-configurable parameters (`DEMO_DIMS=16`, `HNSW_M=16`, `HNSW_EF_CONSTRUCTION=200`, `HNSW_EF_SEARCH=50`, `CHUNK_WORDS=250`, `CHUNK_OVERLAP_WORDS=30`, `DOC_MAX_DISTANCE=0.7`, Ollama URLs/models, `HOST`, `PORT`). |
| `app/core/distance_metrics.py` | `euclidean`, `cosine`, `manhattan`, `get_dist_fn` | Vector distance calculations using `numpy.float64` arrays. |
| `app/core/embeddings.py` | `VectorItem`, `DEMO_VECTORS`, `compute_pca_2d` | Core vector dataclass, the 20 original 16D demo vectors, and scikit-learn `PCA` helper. |
| `app/core/vector_store.py` | `VectorStore`, `load_demo_vectors` | Thread-safe (`threading.RLock`) unified store syncing inserts/deletes across `BruteForce`, `KDTree`, and `HNSW`. |
| `app/algorithms/brute_force.py` | `BruteForce` | Exact linear scan k-NN index. |
| `app/algorithms/kd_tree.py` | `KDTree`, `KDNode` | Axis-aligned binary space partitioning index with `rebuild()` support on deletion. |
| `app/algorithms/hnsw.py` | `HNSW`, `HNSWNode` | Multilayer navigable small-world graph with pruning, deletion, and topology stats. |
| `app/rag/chunker.py` | `chunk_text` | Splits documents into overlapping word windows. |
| `app/rag/document_store.py` | `DocumentStore`, `DocItem` | Stores chunk text and embeddings; queries `BruteForce` when `< 10` chunks or `HNSW` otherwise. |
| `app/rag/retriever.py` | `Retriever`, `RetrievedChunk` | Embeds user questions via Ollama and filters retrieved chunks by cosine distance (`<= 0.7`). |
| `app/rag/generator.py` | `RAGGenerator`, `build_rag_prompt` | Formats retrieved context chunks into the RAG prompt and requests generation from Ollama. |
| `app/services/ollama_service.py` | `OllamaService` | Synchronous `httpx` wrapper for `/api/tags`, `/api/embeddings`, and `/api/generate`. |
| `app/services/benchmark.py` | `run_algorithm_benchmark` | Runs Brute Force, KD-Tree, and HNSW on the same query and reports microsecond latencies. |

---

## End-to-End RAG Data Flow

```mermaid
flowchart LR
    Doc["Raw Document Text"] -->|"chunk_text(250, 30)"| Chunks["Overlapping Chunks"]
    Chunks -->|"Ollama /api/embeddings (nomic-embed-text)"| Emb["Chunk Vectors"]
    Emb -->|"DocumentStore.insert"| Index["HNSW + BruteForce Store"]

    Q["User Question"] -->|"Ollama /api/embeddings"| QVec["Query Vector"]
    QVec -->|"DocumentStore.search (cosine <= 0.7)"| TopK["Top-K Context Chunks"]
    Index --> TopK
    TopK -->|"build_rag_prompt"| Prompt["Augmented Prompt"]
    Q --> Prompt
    Prompt -->|"Ollama /api/generate (llama3.2)"| Answer["Generated Answer + Contexts"]
```

1. **Ingestion**: `POST /doc/insert` validates `title` and `text`, splits `text` with `chunk_text`, embeds each chunk via `OllamaService.embed`, and stores chunks in `DocumentStore`.
2. **Retrieval**: `POST /doc/ask` (or `/doc/search`) embeds `question` via `OllamaService.embed` and queries `DocumentStore.search` using cosine distance (`max_dist=0.7`).
3. **Generation**: `build_rag_prompt` injects numbered context chunks alongside the question and sends the prompt to `OllamaService.generate` (`stream=False`), returning the LLM answer along with the exact retrieved context chunks and their distances.
