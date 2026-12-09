# NeuralVault

**NeuralVault** is a modular, locally hosted **Vector Database & Retrieval-Augmented Generation (RAG) Engine** built with Python, FastAPI, NumPy, scikit-learn, Uvicorn, and Ollama.

It combines multiple vector search algorithms, configurable distance metrics, document ingestion, semantic retrieval, and LLM-powered question answering in a unified developer dashboard.

Designed with modular architecture and local AI workflows in mind, NeuralVault provides an environment for exploring vector similarity search, benchmarking indexing algorithms, and building context-aware AI applications.

---

## Key Features

| Category | Capabilities |
|---|---|
| **Search Algorithms** | HNSW (multilayer navigable small-world graph with pruning and deletion), KD-Tree (axis-aligned spatial partitioning), and Brute Force (exact scan) |
| **Distance Metrics** | Cosine, Euclidean (L₂), and Manhattan (L₁) distance |
| **Demo Dataset & PCA** | 20 preloaded 16D semantic vectors across 4 categories (`cs`, `math`, `food`, `sports`) with an interactive 2D PCA scatter plot |
| **Benchmarking & Telemetry** | Microsecond latency comparison across all 3 algorithms, with live HNSW layer, node, and edge topology inspection |
| **Document Ingestion** | Overlapping word chunker (250 words / 30 overlap), `.txt` / `.md` upload or text paste, and 768D embeddings through Ollama `nomic-embed-text` |
| **RAG Question Answering** | Semantic retrieval via HNSW (with Brute Force fallback for fewer than 10 chunks) and context-grounded answers using Ollama `llama3.2` |
| **REST API & Dashboard** | 14 FastAPI endpoints, CORS, Pydantic validation, graceful offline error handling, and a dark developer-dashboard UI |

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
    Chunker --> Ollama["OllamaService"]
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
| [API Reference](docs/API_REFERENCE.md) | REST endpoint specifications with request and response examples |
| [Testing & Results](docs/TESTING_AND_RESULTS.md) | Pytest suite, live Ollama checks, algorithm/metric matrix, and limitations |
| [References](docs/REFERENCES.md) | Technical references and library documentation |

---

## Project Structure

```text
NeuralVault/
├── app/
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── brute_force.py
│   │   ├── kd_tree.py
│   │   └── hnsw.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── distance_metrics.py
│   │   ├── embeddings.py
│   │   └── vector_store.py
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── document_store.py
│   │   ├── retriever.py
│   │   └── generator.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── ollama_service.py
│   │   └── benchmark.py
│   ├── __init__.py
│   ├── config.py
│   └── main.py
├── docs/
│   ├── PROJECT_OVERVIEW.md
│   ├── SYSTEM_ARCHITECTURE.md
│   ├── ALGORITHMS.md
│   ├── RAG_PIPELINE.md
│   ├── API_REFERENCE.md
│   ├── TESTING_AND_RESULTS.md
│   └── REFERENCES.md
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── data/
├── tests/
│   ├── test_algorithms.py
│   └── test_vector_store.py
├── main.cpp
├── httplib.h
├── index.html
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Prerequisites & Installation

### 1. Requirements

- Python 3.10+
- pip
- Git
- Ollama (required for document embeddings and AI question answering)

### 2. Clone the Repository

```bash
git clone https://github.com/Yashmathur05/NeuralVault.git
cd NeuralVault
```

### 3. Create a Python Environment

Using standard `venv`:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Alternatively, using `uv`:

```powershell
uv venv .venv --python 3.12
uv pip install -r requirements.txt
```

---

## Ollama Setup

NeuralVault uses Ollama for local embedding generation and LLM-powered responses.

1. Install Ollama from [ollama.com](https://ollama.com).
2. Download the required models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

3. Start the Ollama service if it is not already running:

```powershell
ollama serve
```

**Note:** Vector search, algorithm benchmarking, PCA visualization, and HNSW inspection work independently of Ollama. Document embedding and RAG features require the Ollama service and configured models.

---

## Running NeuralVault

Start the backend and dashboard:

```powershell
.venv\Scripts\python.exe -m app.main
```

Alternatively, launch using Uvicorn:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Open the application in your browser:

```text
http://localhost:8080
```

### Configuration

The following environment variables can be used to customize the application:

| Variable | Default | Description |
|---|---|---|
| `NEURALVAULT_PORT` | `8080` | Backend server port |
| `NEURALVAULT_HOST` | `0.0.0.0` | Backend host |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama API endpoint |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `OLLAMA_GEN_MODEL` | `llama3.2` | Text generation model |

---

## REST API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serve the NeuralVault dashboard |
| `GET` | `/search` | Perform k-NN vector search |
| `POST` | `/insert` | Insert a 16D vector with metadata |
| `DELETE` | `/delete/{item_id}` | Delete a demo vector |
| `GET` | `/items` | List demo vectors |
| `GET` | `/benchmark` | Compare search algorithm latencies |
| `GET` | `/hnsw-info` | Inspect HNSW graph topology |
| `POST` | `/doc/insert` | Chunk, embed, and index a document |
| `GET` | `/doc/list` | List stored document chunks |
| `DELETE` | `/doc/delete/{doc_id}` | Delete a document chunk |
| `POST` | `/doc/search` | Retrieve relevant document chunks |
| `POST` | `/doc/ask` | Execute the complete RAG pipeline |
| `GET` | `/status` | Check Ollama availability and store status |
| `GET` | `/stats` | View index statistics and supported algorithms |

For detailed request parameters, schemas, and response examples, see [API Reference](docs/API_REFERENCE.md).

---

## Testing

Run the automated test suite:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

The test suite covers:

- Distance metric calculations
- Brute Force vector search
- KD-Tree indexing and search
- HNSW graph operations
- VectorStore functionality
- Document chunking and retrieval
- DocumentStore operations
- FastAPI endpoint behavior

See [Testing & Results](docs/TESTING_AND_RESULTS.md) for detailed test observations and limitations.

---

## Known Limitations

- **In-memory storage:** Demo vectors and indexed document chunks are stored in memory and reset when the server restarts.
- **Local model dependency:** Document embedding and RAG generation require a running Ollama service with the configured models.
- **Embedding dimensions:** DocumentStore uses the embedding dimension established by the first indexed chunk. Changing embedding models may require clearing the document store or restarting the server.
- **Browser automation:** Automated Chrome DevTools testing was not completed in the test environment; interactive UI flows were verified manually.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| Backend | FastAPI, Uvicorn |
| Numerical Computing | NumPy |
| Machine Learning Utilities | scikit-learn |
| Vector Search | Brute Force, KD-Tree, HNSW |
| Local AI Runtime | Ollama |
| Embedding Model | nomic-embed-text |
| Language Model | llama3.2 |
| Frontend | HTML, CSS, JavaScript |
| Testing | Pytest |

---

## License

This project is distributed under the MIT License. See the [LICENSE](LICENSE) file for details.
