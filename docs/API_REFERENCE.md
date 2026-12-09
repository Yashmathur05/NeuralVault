# NeuralVault — REST API Reference

Base URL (default): `http://localhost:8080`

All endpoints include permissive CORS headers (`allow_origins=["*"]`, `allow_methods=["*"]`, `allow_headers=["*"]`). Validation errors return JSON containing an `"error"` field.

---

## Frontend & Static Assets

### `GET /`
Serves `frontend/index.html` (`text/html`).

### `GET /static/{path}`
Serves static frontend assets (`style.css`, `script.js`) from `frontend/`.

---

## Demo Vector Endpoints

### `GET /search`
Runs k-NN search over the 16D vector store.

**Query Parameters:**
- `v` (required): Comma-separated 16-float vector string
- `k` (optional, default `5`, range `1..100`): Number of nearest neighbors
- `metric` (optional, default `cosine`): `cosine`, `euclidean`, or `manhattan`
- `algo` (optional, default `hnsw`): `hnsw`, `kdtree`, or `bruteforce`
- `ef` (optional, range `1..500`): Override `efSearch` when `algo=hnsw`

**Response (`200 OK`):**
```json
{
  "results": [
    {
      "id": 2,
      "metadata": "Binary Search Tree: O(log n) search and insert",
      "category": "cs",
      "distance": 0.001029,
      "embedding": [0.88, 0.82, "..."]
    }
  ],
  "latencyUs": 137,
  "algo": "hnsw",
  "metric": "cosine"
}
```

**Error (`400 Bad Request`):**
```json
{"error": "need 16D vector"}
```

---

### `POST /insert`
Inserts a 16D vector into `BruteForce`, `KDTree`, and `HNSW` (using `cosine` distance for HNSW linking).

**Request Body:**
```json
{
  "metadata": "Trie: prefix tree for autocomplete",
  "category": "cs",
  "embedding": [0.91, 0.85, 0.77, 0.73, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08]
}
```

**Response (`200 OK`):**
```json
{"id": 21}
```

---

### `DELETE /delete/{item_id}`
Deletes a vector by integer ID across all three indices (rebuilding `KDTree`).

**Response (`200 OK`):**
```json
{"ok": true}
```

---

### `GET /items`
Lists stored demo vectors ordered by `id`.

**Query Parameters:**
- `category` (optional): Case-insensitive category filter (`cs`, `math`, `food`, `sports`, `doc`)

**Response (`200 OK`):**
```json
[
  {
    "id": 1,
    "metadata": "Linked List: nodes connected by pointers",
    "category": "cs",
    "embedding": [0.9, 0.85, "..."]
  }
]
```

---

### `GET /benchmark`
Benchmarks `BruteForce`, `KDTree`, and `HNSW` on the same query vector.

**Query Parameters:**
- `v` (required): Comma-separated 16-float vector string
- `k` (optional, default `5`, range `1..100`)
- `metric` (optional, default `cosine`): `cosine`, `euclidean`, or `manhattan`

**Response (`200 OK`):**
```json
{
  "bruteforceUs": 106,
  "kdtreeUs": 44,
  "hnswUs": 117,
  "itemCount": 20
}
```

---

### `GET /hnsw-info`
Returns HNSW graph configuration, per-layer counts, nodes, and undirected edges.

**Response (`200 OK`):**
```json
{
  "topLayer": 1,
  "nodeCount": 20,
  "m": 16,
  "efConstruction": 200,
  "efSearch": 50,
  "nodesPerLayer": [20, 4],
  "edgesPerLayer": [190, 6],
  "nodes": [{"id": 1, "metadata": "...", "category": "cs", "maxLyr": 0}],
  "edges": [{"src": 1, "dst": 2, "lyr": 0}]
}
```

---

## Document & RAG Endpoints

### `POST /doc/insert`
Splits text into overlapping 250-word chunks (`30`-word overlap), generates embeddings via Ollama (`nomic-embed-text`), and stores them in `DocumentStore`.

**Request Body:**
```json
{
  "title": "Orion-7 Protocol",
  "text": "Full document text..."
}
```

**Response (`200 OK`):**
```json
{
  "ids": [1, 2],
  "chunks": 2,
  "dims": 768
}
```

**Errors:** `400` (`{"error": "need title and text"}`) or `503` when Ollama is unavailable.

---

### `GET /doc/list`
Lists all stored document chunks with a 120-character preview and word count.

**Response (`200 OK`):**
```json
[
  {
    "id": 1,
    "title": "Orion-7 Protocol [1/2]",
    "preview": "Project Orion-7 Telemetry Protocol Specification...",
    "words": 250
  }
]
```

---

### `DELETE /doc/delete/{doc_id}`
Removes a stored document chunk by integer ID.

**Response (`200 OK`):**
```json
{"ok": true}
```

---

### `POST /doc/search`
Embeds a question and retrieves up to `k` document chunks within `DOC_MAX_DISTANCE` (`0.7`).

**Request Body:**
```json
{
  "question": "What TCP port and heartbeat interval does Orion-7 use?",
  "k": 3
}
```

**Response (`200 OK`):**
```json
{
  "contexts": [
    {
      "id": 1,
      "title": "Orion-7 Protocol [1/2]",
      "text": "...",
      "distance": 0.264
    }
  ]
}
```

---

### `POST /doc/ask`
Full RAG pipeline: embeds the question, retrieves top-`k` chunks, and generates an answer with `llama3.2`.

**Request Body:**
```json
{
  "question": "What is the exact TCP port, encryption algorithm, and heartbeat interval of Project Orion-7?",
  "k": 3
}
```

**Response (`200 OK`):**
```json
{
  "answer": "The exact TCP port used by Project Orion-7 is 9472...",
  "model": "llama3.2",
  "contexts": [
    {
      "id": 1,
      "title": "Orion-7 Protocol [1/2]",
      "text": "...",
      "distance": 0.264
    }
  ],
  "docCount": 2
}
```

---

## Status & Stats Endpoints

### `GET /status`
Reports Ollama availability, installed models, configured embed/gen models, and store counts.

**Response (`200 OK`):**
```json
{
  "ollamaAvailable": true,
  "availableModels": ["llama3.2:latest", "nomic-embed-text:latest"],
  "embedModel": "nomic-embed-text",
  "genModel": "llama3.2",
  "docCount": 0,
  "docDims": 0,
  "demoDims": 16,
  "demoCount": 20
}
```

### `GET /stats`
Returns demo vector index statistics and supported algorithms/metrics.

**Response (`200 OK`):**
```json
{
  "count": 20,
  "dims": 16,
  "algorithms": ["bruteforce", "kdtree", "hnsw"],
  "metrics": ["euclidean", "cosine", "manhattan"]
}
```
