"""Configuration settings for NeuralVault."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
FRONTEND_DIR: Path = BASE_DIR / "frontend"
DATA_DIR: Path = BASE_DIR / "data"

# Demo vector index settings
DEMO_DIMS: int = 16
DEFAULT_TOP_K: int = 5

# HNSW parameters
HNSW_M: int = int(os.getenv("HNSW_M", "16"))
HNSW_EF_CONSTRUCTION: int = int(os.getenv("HNSW_EF_CONSTRUCTION", "200"))
HNSW_EF_SEARCH: int = int(os.getenv("HNSW_EF_SEARCH", "50"))
HNSW_SEED: int = 42

# RAG chunking & retrieval settings
CHUNK_WORDS: int = int(os.getenv("CHUNK_WORDS", "250"))
CHUNK_OVERLAP_WORDS: int = int(os.getenv("CHUNK_OVERLAP_WORDS", "30"))
DOC_MAX_DISTANCE: float = float(os.getenv("DOC_MAX_DISTANCE", "0.7"))

# Ollama settings
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_GEN_MODEL: str = os.getenv("OLLAMA_GEN_MODEL", "llama3.2")

# Server settings
HOST: str = os.getenv("NEURALVAULT_HOST", "0.0.0.0")
PORT: int = int(os.getenv("NEURALVAULT_PORT", "8080"))
