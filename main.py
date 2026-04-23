"""
CampusAssist KG-RAG — FastAPI Backend (General-Purpose v2.1)
Upload any file, ask questions, compare vanilla vs KG-RAG.
Auto-discovers entities and grouping columns from CSV data.
"""

import os
import uuid
import traceback
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from services.parser import parse_file
from services.chunker import chunk_text, chunk_csv
from services.embedder import embed_chunks
from services.entity_extractor import (
    extract_entities, detect_term_context,
    discover_csv_entities, set_dynamic_context,
)
from services.relation_extractor import extract_relationships
from services.chroma_store import (
    store_chunks as chroma_store_chunks,
    clear_all as chroma_clear,
)
from services.neo4j_store import (
    init_schema, store_document, store_chunk,
    store_entity, store_relationship, create_cooccurrence_relationships,
    clear_all as neo4j_clear,
)
from services.retriever_vanilla import retrieve_and_answer as vanilla_retrieve
from services.retriever_kg import retrieve_and_answer as kg_retrieve
from services.query_classifier import classify_query
from services.eval_logger import log_evaluation
from config import UPLOAD_DIR

app = FastAPI(title="CampusAssist KG-RAG API", version="2.1.0")

os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.on_event("startup")
def startup():
    """Initialize Neo4j schema on app startup."""
    try:
        init_schema()
        print("[INFO] Neo4j schema initialized successfully.")
    except Exception as e:
        print(f"[WARN] Neo4j schema init failed (is Neo4j running?): {e}")


class AskRequest(BaseModel):
    question: str
    mode: str = "vanilla"


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload → parse → chunk → embed → store in ChromaDB + Neo4j.
    For CSV files: auto-discovers grouping columns and entity keywords.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in {".txt", ".pdf", ".docx", ".csv"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Supported: .txt, .pdf, .docx, .csv",
        )

    doc_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{doc_id}{ext}")
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        # Clear previous data
        print(f"[INFO] Clearing previous data...")
        try:
            chroma_clear()
        except Exception as e:
            print(f"[WARN] ChromaDB clear: {e}")
        try:
            neo4j_clear()
            init_schema()
        except Exception as e:
            print(f"[WARN] Neo4j clear: {e}")

        # Step 0: CSV auto-discovery (general-purpose)
        if ext == ".csv":
            print(f"[INFO] Running CSV auto-discovery...")
            dynamic_kw, grouping_values = discover_csv_entities(file_path)
            set_dynamic_context(dynamic_kw, grouping_values)
            print(f"[INFO] Discovered {len(dynamic_kw)} keywords, "
                  f"{len(grouping_values)} grouping values: {grouping_values[:10]}")
        else:
            # Non-CSV files: clear any previous dynamic context
            set_dynamic_context({}, [])

        # Step 1: Parse
        print(f"[INFO] Parsing {file.filename}...")
        raw_text, file_type, is_tabular = parse_file(file_path)
        if not raw_text.strip():
            raise HTTPException(status_code=400, detail="File contains no extractable text.")
        print(f"[INFO] Parsed: {len(raw_text)} chars, type={file_type}, tabular={is_tabular}")

        # Step 2: Chunk
        if is_tabular:
            chunks = chunk_csv(raw_text, doc_id)
        else:
            chunks = chunk_text(raw_text, doc_id)
        print(f"[INFO] Created {len(chunks)} chunks")

        # Step 3: Embed
        print(f"[INFO] Generating embeddings...")
        chunks = embed_chunks(chunks)
        print(f"[INFO] Embeddings done")

        # Step 4: Store in ChromaDB (vanilla RAG)
        chroma_store_chunks(chunks)
        print(f"[INFO] Stored in ChromaDB")

        # Step 5: Store in Neo4j (KG-RAG) with term-aware processing
        store_document(doc_id, file.filename, file_type, datetime.utcnow().isoformat())

        total_entities = 0
        total_relationships = 0
        terms_found = set()

        for idx, chunk in enumerate(chunks):
            print(f"[INFO] Processing chunk {idx+1}/{len(chunks)}...")

            # Detect term/grouping context for this chunk
            term_context = detect_term_context(chunk["text"])
            if term_context:
                terms_found.add(term_context)

            # Store chunk with term_context
            store_chunk(chunk, term_context=term_context)

            # Extract entities
            try:
                entities = extract_entities(chunk["text"])
                for entity in entities:
                    store_entity(entity, chunk["chunk_id"], term_context=term_context)
                    total_entities += 1
                print(f"[INFO]   Chunk {idx+1}: {len(entities)} entities, term={term_context or 'none'}")
            except Exception as e:
                print(f"[WARN]   Entity extraction failed for chunk {idx+1}: {e}")
                entities = []

            # Extract relationships between entities
            if len(entities) >= 2:
                try:
                    rels = extract_relationships(chunk["text"], entities)
                    for rel in rels:
                        store_relationship(rel["source"], rel["relation"], rel["target"])
                        total_relationships += 1
                except Exception as e:
                    print(f"[WARN]   Relation extraction failed for chunk {idx+1}: {e}")

        # Co-occurrence relationships
        try:
            create_cooccurrence_relationships()
        except Exception as e:
            print(f"[WARN] Co-occurrence failed: {e}")

        print(
            f"[INFO] DONE: {file.filename} — {len(chunks)} chunks, "
            f"{total_entities} entities, {total_relationships} relationships, "
            f"terms: {terms_found or 'none'}"
        )

        return {
            "doc_id": doc_id,
            "filename": file.filename,
            "file_type": file_type,
            "num_chunks": len(chunks),
            "num_entities": total_entities,
            "num_relationships": total_relationships,
            "terms_found": list(terms_found),
        }

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@app.post("/api/ask")
async def ask_question(request: AskRequest):
    """Ask a question using vanilla RAG, KG-RAG, or compare mode."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    query_type = classify_query(question)
    print(f"[INFO] Question: '{question}' | mode: {request.mode} | type: {query_type}")

    try:
        if request.mode == "vanilla":
            result = vanilla_retrieve(question)
            result["query_type"] = query_type
            log_evaluation(question, result)
            return result

        elif request.mode == "kg":
            result = kg_retrieve(question)
            log_evaluation(question, result)
            return result

        elif request.mode == "compare":
            vanilla_result = vanilla_retrieve(question)
            vanilla_result["query_type"] = query_type

            kg_result = kg_retrieve(question)

            log_evaluation(question, vanilla_result)
            log_evaluation(question, kg_result)

            return {
                "question": question,
                "query_type": query_type,
                "vanilla": vanilla_result,
                "kg": kg_result,
            }

        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid mode: {request.mode}. Use 'vanilla', 'kg', or 'compare'.",
            )

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/api/clear")
async def clear_all_data():
    """Clear all data from ChromaDB and Neo4j."""
    try:
        chroma_clear()
        neo4j_clear()
        init_schema()
        return {"status": "ok", "message": "All data cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clear failed: {str(e)}")


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "CampusAssist KG-RAG", "version": "2.1.0"}
