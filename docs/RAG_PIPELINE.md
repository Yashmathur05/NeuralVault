# NeuralVault — RAG Pipeline Documentation

NeuralVault implements a local Retrieval-Augmented Generation (RAG) pipeline that turns raw text documents into searchable 768-dimensional vector chunks and generates context-grounded answers using local Ollama models.

---

## Pipeline Stages

```mermaid
sequenceDiagram
    participant U as User / Client
    participant API as FastAPI (/doc/*)
    participant C as Chunker
    participant O as Ollama (127.0.0.1:11434)
    participant DS as DocumentStore

    U->>API: POST /doc/insert {title, text}
    API->>C: chunk_text(text, 250, 30)
    C-->>API: list of chunks
    loop For each chunk
        API->>O: POST /api/embeddings (nomic-embed-text)
        O-->>API: embedding vector (768D)
    end
    API->>DS: insert(chunk_title, chunk, emb)
    API-->>U: {ids, chunks, dims}

    U->>API: POST /doc/ask {question, k}
    API->>O: POST /api/embeddings (question)
    O-->>API: query vector
    API->>DS: search(q_emb, k, max_dist=0.7)
    DS-->>API: top-K matching chunks
    API->>O: POST /api/generate (llama3.2 + prompt)
    O-->>API: generated answer
    API-->>U: {answer, model, contexts, docCount}
```

---

## 1. Document Processing & Chunking (`app/rag/chunker.py`)

`chunk_text(text, chunk_words=250, overlap_words=30)`:
- Splits input text on whitespace (`text.split()`).
- If `len(words) <= chunk_words`, returns `[text.strip()]` as a single chunk.
- Otherwise, slides a window across the word list with `step = chunk_words - overlap_words` (default `220` words), creating overlapping 250-word chunks so sentences spanning chunk boundaries retain context.
- Multi-chunk documents are labeled `<title> [1/N]`, `<title> [2/N]`, etc. in `/doc/insert`.

---

## 2. Ollama Embeddings (`app/services/ollama_service.py`)

- **Model**: `nomic-embed-text` (configurable via `OLLAMA_EMBED_MODEL`).
- **Endpoint**: `POST {OLLAMA_BASE_URL}/api/embeddings` with `{"model": ..., "prompt": text}` (`connect=3s, read=30s`).
- **Dimension Handling**: `DocumentStore` learns its vector dimension dynamically from the first inserted embedding (`768` for `nomic-embed-text`) and validates subsequent inserts against that dimension.
- **Offline Behavior**: If Ollama is unreachable or returns a non-200 status, `embed()` returns `[]` and the API returns `HTTP 503` with setup instructions.

---

## 3. Vector Storage & Retrieval (`app/rag/document_store.py`, `app/rag/retriever.py`)

- `DocumentStore` maintains both an `HNSW(m=16, ef_construction=200, ef_search=50)` index and a `BruteForce` index under a `threading.RLock()`.
- **Hybrid Search Strategy**:
  - When fewer than `10` chunks are stored, `search()` uses `BruteForce.knn` with `cosine` distance for exact small-set recall.
  - When `10` or more chunks are stored, `search()` queries `HNSW.knn` with `cosine` distance.
- **Similarity Filtering**: Results are filtered by `dist <= DOC_MAX_DISTANCE` (default `0.7`), excluding unrelated chunks from the LLM prompt.

---

## 4. Context-Based Generation (`app/rag/generator.py`)

`build_rag_prompt(question, contexts)` formats each retrieved `RetrievedChunk` as:

```text
[1] <chunk.title>:
<chunk.text>
```

and constructs a prompt instructing `llama3.2` (configurable via `OLLAMA_GEN_MODEL`) to answer the question directly using the provided context when relevant, without meta-references to "the context".

`OllamaService.generate(prompt)` calls `POST {OLLAMA_BASE_URL}/api/generate` with `"stream": False` and a `180s` read timeout. `/doc/ask` returns:
- `answer`: Generated LLM text (or an explicit `ERROR:` string if generation fails).
- `model`: Name of the generation model used.
- `contexts`: Array of `{id, title, text, distance}` objects for expandable UI inspection.
- `docCount`: Total number of indexed document chunks.
