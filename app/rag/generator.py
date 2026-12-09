"""RAG prompt builder and answer generator via Ollama LLM."""

from __future__ import annotations

from app.rag.retriever import RetrievedChunk
from app.services.ollama_service import OllamaService


def build_rag_prompt(question: str, contexts: list[RetrievedChunk]) -> str:
    """Construct the RAG prompt using retrieved context chunks."""
    ctx_parts = []
    for idx, chunk in enumerate(contexts, start=1):
        ctx_parts.append(f"[{idx}] {chunk.title}:\n{chunk.text}\n")
    ctx_block = "\n".join(ctx_parts)

    return (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
        "'the context doesn't mention'. Just answer the question naturally.\n\n"
        f"Context:\n{ctx_block}"
        f"Question: {question}\n\n"
        "Answer:"
    )


class RAGGenerator:
    """Generates answers from retrieved contexts using Ollama's chat/generate model."""

    def __init__(self, ollama: OllamaService) -> None:
        self.ollama = ollama

    def generate_answer(
        self, question: str, contexts: list[RetrievedChunk]
    ) -> tuple[bool, str]:
        """Build the prompt and call Ollama to generate an answer."""
        prompt = build_rag_prompt(question, contexts)
        return self.ollama.generate(prompt)
