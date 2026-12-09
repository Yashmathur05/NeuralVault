"""HTTP client for local Ollama embeddings and LLM text generation."""

from __future__ import annotations

import httpx

from app.config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL, OLLAMA_GEN_MODEL


class OllamaService:
    """Wraps Ollama's local REST API for embeddings and generation."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        embed_model: str = OLLAMA_EMBED_MODEL,
        gen_model: str = OLLAMA_GEN_MODEL,
    ) -> None:
        self.base_url: str = base_url.rstrip("/")
        self.embed_model: str = embed_model
        self.gen_model: str = gen_model

    def is_available(self) -> bool:
        """Check whether the local Ollama server is reachable."""
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        """Return model names currently pulled in Ollama, or empty list if offline."""
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                if resp.status_code != 200:
                    return []
                data = resp.json()
                return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        except (httpx.HTTPError, ValueError):
            return []

    def embed(self, text: str) -> list[float]:
        """Generate an embedding vector using Ollama's embedding model."""
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=3.0, read=30.0, write=10.0, pool=5.0)) as client:
                resp = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.embed_model, "prompt": text},
                )
                if resp.status_code != 200:
                    return []
                data = resp.json()
                emb = data.get("embedding")
                if isinstance(emb, list) and emb:
                    return [float(x) for x in emb]
                return []
        except (httpx.HTTPError, ValueError, TypeError):
            return []

    def generate(self, prompt: str) -> tuple[bool, str]:
        """Generate a completion using Ollama's LLM. Returns (ok, text_or_error)."""
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=3.0, read=180.0, write=10.0, pool=5.0)) as client:
                resp = client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.gen_model,
                        "prompt": prompt,
                        "stream": False,
                    },
                )
                if resp.status_code != 200:
                    return False, f"ERROR: Ollama returned HTTP {resp.status_code} for model '{self.gen_model}'."
                data = resp.json()
                return True, str(data.get("response", ""))
        except httpx.HTTPError:
            return False, "ERROR: Ollama unavailable. Run: ollama serve"
        except (ValueError, TypeError):
            return False, "ERROR: Invalid response from Ollama."
