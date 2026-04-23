"""
ChromaDB store — persistent vector storage for vanilla RAG pipeline.
"""

import chromadb
from typing import List, Dict
from config import CHROMA_PATH, CHROMA_COLLECTION

# Initialize ChromaDB client (persistent storage)
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(
    name=CHROMA_COLLECTION,
    metadata={"hnsw:space": "cosine"},
)


def clear_all() -> None:
    """Delete all data from ChromaDB by recreating the collection."""
    global collection
    client.delete_collection(CHROMA_COLLECTION)
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    print("[INFO] ChromaDB cleared — all chunks removed")



def store_chunks(chunks: List[Dict]) -> None:
    """
    Store chunks with embeddings in ChromaDB.

    Args:
        chunks: List of chunk dicts, each must have:
            - chunk_id, doc_id, chunk_index, text, embedding
    """
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=[c["embedding"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[
            {"doc_id": c["doc_id"], "chunk_index": c["chunk_index"]}
            for c in chunks
        ],
    )


def search_chunks(query_embedding: List[float], top_k: int = 5) -> List[Dict]:
    """
    Search for similar chunks by embedding.

    Args:
        query_embedding: 768-dimensional embedding of the user's question.
        top_k: Number of top results to return.

    Returns:
        List of dicts with keys: chunk_id, text, doc_id, chunk_index, distance.
    """
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    chunks = []
    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            chunks.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "doc_id": results["metadatas"][0][i]["doc_id"],
                "chunk_index": results["metadatas"][0][i]["chunk_index"],
                "distance": results["distances"][0][i],
            })
    return chunks
