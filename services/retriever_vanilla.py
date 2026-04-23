"""
Vanilla RAG retriever — baseline embed → search → answer.
No entity extraction, no graph, no term filtering, no prompt engineering.
Pure vector similarity baseline for comparison with GraphRAG.
"""

import requests
from typing import Dict
from services.embedder import embed_text
from services.chroma_store import search_chunks
from config import OLLAMA_BASE_URL, VANILLA_LLM, VANILLA_TOP_K, OLLAMA_TIMEOUT

# Intentionally minimal prompt — this is what a basic RAG tutorial gives you.
# No row-parsing hints, no "look carefully" instructions, no date-quoting rules.
SYSTEM_PROMPT = """Answer the user's question using only the provided context.
If the answer is not in the context, say "This information is not in the uploaded document."
"""


def retrieve_and_answer(question: str, top_k: int = VANILLA_TOP_K) -> Dict:
    """
    Vanilla RAG: embed question -> cosine similarity search -> LLM answer.
    No entity awareness. No term filtering. No text cleaning. Just vectors.
    """
    # Step 1: Embed the question
    try:
        query_embedding = embed_text(question)
    except Exception as e:
        return {
            "answer": f"Embedding error: {str(e)}",
            "chunks": [], "mode": "vanilla",
        }

    # Step 2: Find most similar chunks by cosine distance
    try:
        chunks = search_chunks(query_embedding, top_k=top_k)
    except Exception as e:
        return {
            "answer": f"Search error: {str(e)}",
            "chunks": [], "mode": "vanilla",
        }

    if not chunks:
        return {
            "answer": "No documents have been uploaded yet. Please upload a document first.",
            "chunks": [], "mode": "vanilla",
        }

    # Step 3: Build context from raw chunks (no cleaning — vanilla gets noise too)
    context = "\n\n".join(
        f"Chunk {i+1}: {c['text']}" for i, c in enumerate(chunks)
    )

    # Step 4: Send to LLM with minimal prompt
    prompt = f"""{SYSTEM_PROMPT}

Context:
{context}

Question: {question}

Answer:"""

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": VANILLA_LLM,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.4, "num_predict": 300},
            },
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        answer = response.json().get("response", "").strip()
        if not answer:
            answer = "The model returned an empty response."
    except Exception as e:
        answer = f"LLM error: {str(e)}"

    return {
        "answer": answer,
        "chunks": chunks,
        "mode": "vanilla",
    }
