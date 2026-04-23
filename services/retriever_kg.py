"""
GraphRAG retriever — general-purpose entity + graph + adaptive scoring pipeline.
Entity extraction → Neo4j graph search → embedding search → merge & rerank → LLM answer.

Key improvement: ALWAYS combines entity-matched chunks with embedding-matched chunks,
so the right chunk is never missed even when entity extraction is noisy.
"""

import re
import numpy as np
import requests
from typing import Dict, List
from services.embedder import embed_text
from services.entity_extractor import extract_entities_from_question, get_known_grouping_values
from services.neo4j_store import (
    search_by_entities, get_all_entity_names, get_all_term_names, get_all_chunks,
)
from services.query_classifier import classify_query, extract_term_from_question
from config import (
    OLLAMA_BASE_URL, ANSWER_LLM, KG_TOP_K, KG_CANDIDATE_MULTIPLIER,
    ALL_MATCH_BONUS, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    OLLAMA_TIMEOUT,
)

SYSTEM_PROMPT = """You are a precise document Q&A assistant powered by a knowledge graph.
You have been given CONTEXT chunks that were retrieved using entity matching and graph traversal — not just vector similarity.

INSTRUCTIONS:
1. Read ALL context chunks carefully. Pay special attention to the MATCHED ENTITIES and TERM FILTER provided — they indicate exactly what the question targets.
2. Use the matched entities to locate the precise piece of information. Do not guess from similar-looking data.
3. When the TERM FILTER is set (e.g., "spring 2026"), ONLY use information from chunks tagged with that term. Ignore data from other terms even if it looks similar.
4. Give a thorough, detailed answer. Elaborate and provide full context — longer answers are welcome. However, do NOT start your answer by referencing chunks (no "According to Chunk 1..." at the beginning). Just start with the actual answer. After you have fully answered the question, place any chunk or source references at the very end of your response.
5. Be precise with dates, names, and numbers — quote them exactly as they appear in the context.
6. If the context genuinely does not contain the answer, say "This information is not in the uploaded document."
7. Never fabricate information. Only use what is explicitly in the provided chunks."""

_URL_PATTERN = re.compile(r'https?://\S+')
_SOURCE_PATTERN = re.compile(r'\s*—?\s*source:\s*', re.IGNORECASE)


def _clean_for_llm(text: str) -> str:
    """Strip URLs and source tags from chunk text so the LLM focuses on data."""
    text = _URL_PATTERN.sub('', text)
    text = _SOURCE_PATTERN.sub(' ', text)
    text = re.sub(r'—\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two vectors."""
    try:
        a_arr = np.array(a, dtype=np.float32)
        b_arr = np.array(b, dtype=np.float32)
        norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
        if norm < 1e-10:
            return 0.0
        return float(np.dot(a_arr, b_arr) / norm)
    except Exception:
        return 0.0


def retrieve_and_answer(question: str, top_k: int = KG_TOP_K) -> Dict:
    """
    GraphRAG pipeline: extract entities → graph search → embedding search → merge → rerank → LLM.
    Always combines entity-matched chunks with embedding-matched chunks for maximum recall.
    """
    # Step 0: Classify query type
    query_type = classify_query(question)
    print(f"[KG-RAG] Query type: {query_type}")

    # Step 1: Get known terms
    try:
        neo4j_terms = get_all_term_names()
        dynamic_terms = get_known_grouping_values()
        all_known_terms = list(set(neo4j_terms + dynamic_terms))
    except Exception as e:
        print(f"[KG-RAG] WARN: Failed to get terms: {e}")
        all_known_terms = get_known_grouping_values()

    # Step 2: Extract term filter from question
    term_filter = extract_term_from_question(question, known_terms=all_known_terms)
    print(f"[KG-RAG] Term filter: {term_filter}")

    # Step 3: Get all known entity names for Pass 4
    try:
        known_names = get_all_entity_names()
    except Exception as e:
        print(f"[KG-RAG] WARN: get_all_entity_names failed: {e}")
        known_names = None

    # Step 4: Extract entities from the question (5-pass with filtering)
    entity_names = []
    try:
        question_entities = extract_entities_from_question(question, known_names)
        entity_names = [e["name"] for e in question_entities]
    except Exception as e:
        print(f"[KG-RAG] WARN: Entity extraction failed: {e}")

    print(f"[KG-RAG] Entities: {entity_names}")

    # Step 5: Get graph chunks from BOTH entity search AND embedding search, then merge
    entity_chunks = []
    all_chunks = []

    # 5a: Entity-matched chunks from Neo4j
    if entity_names:
        try:
            entity_chunks = search_by_entities(
                entity_names,
                term_filter=term_filter,
                top_k=top_k * KG_CANDIDATE_MULTIPLIER,
            )
            print(f"[KG-RAG] Entity search returned {len(entity_chunks)} chunks")
        except Exception as e:
            print(f"[KG-RAG] WARN: Entity search failed: {e}")

    # 5b: ALWAYS get all chunks for embedding-based scoring too
    try:
        all_chunks = get_all_chunks()
    except Exception as e:
        print(f"[KG-RAG] WARN: get_all_chunks failed: {e}")

    # 5c: Merge — entity chunks take priority, fill with all chunks
    seen_ids = set()
    merged_chunks = []

    # Add entity-matched chunks first (they have match metadata)
    for chunk in entity_chunks:
        cid = chunk.get("chunk_id", "")
        if cid not in seen_ids:
            seen_ids.add(cid)
            merged_chunks.append(chunk)

    # Add remaining chunks from full corpus
    for chunk in all_chunks:
        cid = chunk.get("chunk_id", "")
        if cid not in seen_ids:
            seen_ids.add(cid)
            # Apply term filter bonus
            if term_filter and chunk.get("term_context", "").lower() == term_filter.lower():
                chunk["term_match"] = 1
            else:
                chunk["term_match"] = chunk.get("term_match", 0)
            merged_chunks.append(chunk)

    if not merged_chunks:
        return {
            "answer": "No documents have been uploaded yet. Please upload a document first.",
            "chunks": [], "mode": "kg",
            "entities_found": entity_names, "query_type": query_type,
            "term_filter": term_filter,
        }

    print(f"[KG-RAG] Scoring {len(merged_chunks)} total chunks")

    # Step 6: Score all chunks using entity match + embedding similarity + term bonus
    try:
        query_embedding = embed_text(question)
    except Exception:
        query_embedding = None

    total_query_entities = max(len(entity_names), 1)

    for chunk in merged_chunks:
        # Entity score: how many of the query's entities match this chunk
        entity_count = chunk.get("entity_match_count", 0)
        entity_score = entity_count / total_query_entities if total_query_entities > 0 else 0

        # Embedding score: semantic similarity between question and chunk
        emb_score = 0.0
        if query_embedding and chunk.get("embedding"):
            emb_score = cosine_similarity(query_embedding, chunk["embedding"])

        # Term bonus: does this chunk belong to the filtered term
        term_bonus = chunk.get("term_match", 0)

        # Keyword overlap: count how many question words appear in the chunk text
        # This bridges the gap between entity extraction and raw text matching
        q_words = set(question.lower().split())
        # Remove very common words
        q_words -= {"what", "is", "the", "a", "an", "of", "in", "for", "to", "and",
                     "how", "does", "do", "did", "was", "were", "are", "it", "its",
                     "at", "by", "on", "with", "from", "this", "that", "which", "who",
                     "compare", "compared", "between", "vs"}
        chunk_text_lower = chunk.get("text", "").lower()
        overlap_count = sum(1 for w in q_words if w in chunk_text_lower)
        keyword_score = min(overlap_count / max(len(q_words), 1), 1.0)

        # Combined score: weighted combination
        # Embedding gets high weight to ensure semantic relevance always matters
        # Entity match is a strong signal when available
        # Keyword overlap catches domain terms the entity extractor missed
        #
        # SCORING PHILOSOPHY:
        # Embedding similarity is the PRIMARY signal — it always finds semantically relevant chunks.
        # Entity matching is a BOOST — it helps disambiguate between semantically similar chunks.
        # Keyword overlap catches domain terms that entity extraction might have missed.
        # Term bonus helps with temporal/categorical disambiguation.
        #
        # Weight embedding highest so that the right chunk always surfaces,
        # even when entity extraction is noisy.
        entity_boost = min(entity_count * 0.05, 0.15)  # small per-entity boost, capped
        score = (emb_score * 0.50) + (keyword_score * 0.25) + (term_bonus * 0.10) + entity_boost

        # Bonus if ALL query entities match this chunk
        if entity_count >= total_query_entities and total_query_entities > 0 and entity_names:
            score += ALL_MATCH_BONUS

        chunk["similarity"] = score

    merged_chunks.sort(key=lambda c: c.get("similarity", 0), reverse=True)
    top_chunks = merged_chunks[:top_k]

    for i, c in enumerate(top_chunks):
        print(f"[KG-RAG]   #{i+1}: score={c['similarity']:.3f}, "
              f"entity_match={c.get('entity_match_count', 0)}, "
              f"term={c.get('term_context', '')}, "
              f"matched={c.get('matched_entities', [])[:5]}")

    # Step 7: Build context and generate answer
    context_parts = []
    all_matched_entities = set()
    for i, c in enumerate(top_chunks):
        matched = c.get("matched_entities", [])
        all_matched_entities.update(matched)
        entity_str = ", ".join(matched[:10]) if matched else "none"
        term_str = c.get("term_context", "unknown")
        context_parts.append(
            f"--- Chunk {i+1} (term: {term_str}, matched: {entity_str}) ---\n{_clean_for_llm(c['text'])}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""{SYSTEM_PROMPT}

MATCHED ENTITIES: {', '.join(all_matched_entities) if all_matched_entities else 'none'}
TERM FILTER: {term_filter or 'none'}

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": ANSWER_LLM,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": LLM_TEMPERATURE,
                    "num_predict": LLM_MAX_TOKENS,
                    "top_p": 0.9,
                },
            },
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        answer = response.json().get("response", "").strip()
        if not answer:
            answer = "The model returned an empty response. Please try rephrasing."
    except Exception as e:
        answer = f"LLM error: {str(e)}"

    return {
        "answer": answer,
        "chunks": [
            {
                "chunk_id": c.get("chunk_id", ""),
                "text": c.get("text", ""),
                "matched_entities": c.get("matched_entities", []),
                "similarity": round(c.get("similarity", 0.0), 4),
                "term_context": c.get("term_context", ""),
            }
            for c in top_chunks
        ],
        "mode": "kg",
        "entities_found": entity_names,
        "query_type": query_type,
        "term_filter": term_filter,
    }
