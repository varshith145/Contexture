"""
Embedding service — generate 768-dim embeddings via nomic-embed-text on Ollama.
"""

import requests
from typing import List
from config import OLLAMA_BASE_URL, EMBEDDING_MODEL


def embed_text(text: str) -> List[float]:
    """
    Generate an embedding for a single text string.

    Args:
        text: The text to embed.

    Returns:
        List of 768 floats representing the embedding vector.

    Raises:
        Exception: If the Ollama API call fails.
    """
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={
            "model": EMBEDDING_MODEL,
            "prompt": text,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def embed_chunks(chunks: List[dict]) -> List[dict]:
    """
    Generate embeddings for a list of chunks. Adds 'embedding' key to each chunk dict.

    Args:
        chunks: List of chunk dictionaries (must have 'text' key).

    Returns:
        Same list of chunk dictionaries, each now containing an 'embedding' key.
    """
    for chunk in chunks:
        chunk["embedding"] = embed_text(chunk["text"])
    return chunks
