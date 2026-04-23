# Contexture

**Hybrid Graph-Vector Retrieval with Adaptive Scoring for RAG**

Contexture is a knowledge graph-enhanced RAG system that combines vector-based similarity search with a structured knowledge graph to improve retrieval accuracy. Standard vanilla RAG retrieves chunks using embedding similarity alone, which fails when semantically similar chunks refer to different contexts. Contexture solves this by extracting entities, building a structured graph in Neo4j, and applying an adaptive scoring formula that dynamically adjusts weights based on query type.

---

## How It Works

```
Document → Parse → Chunk → Embed → Store (ChromaDB + Neo4j)
                                      ↓
Question → Entity Extraction → Graph Search + Vector Search → Adaptive Scoring → LLM Answer
```

**Upload pipeline:**
1. Parse uploaded files (TXT, PDF, DOCX, CSV)
2. Chunk text with configurable overlap
3. Generate embeddings via Ollama (`nomic-embed-text`)
4. Store embeddings in ChromaDB (vanilla RAG baseline)
5. Extract entities (spaCy NER + keyword matching + regex)
6. Extract relationships between entities via LLM
7. Build a knowledge graph in Neo4j with entity, chunk, and term nodes

**Query pipeline (Contexture mode):**
1. Classify query type (temporal, relational, definitional, aggregate, general)
2. Extract entities from the question (5-pass pipeline with noise filtering)
3. Detect term/context filter (e.g., "Spring 2026")
4. Search Neo4j graph by matched entities
5. Combine with embedding-based search for maximum recall
6. Score using adaptive formula: `embedding × 0.50 + keyword × 0.25 + term_bonus × 0.10 + entity_boost`
7. Generate answer with the top-ranked chunks as context

**Why Contexture outperforms vanilla RAG:**
Consider _"When is the withdrawal deadline for Spring 2026?"_ — both Fall 2025 and Spring 2026 chunks contain "withdrawal deadline" with nearly identical embeddings. Vanilla RAG might return the wrong semester. Contexture searches the graph for chunks matching "withdrawal deadline", filters by "Spring 2026", and applies a term bonus to ensure the correct chunk ranks first.

---

## Demo

| Landing Page | Comparison View |
|:---:|:---:|
| Upload any document and ask questions | Side-by-side Vanilla RAG vs Contexture |

The frontend provides three modes:
- **Compare** — runs both pipelines side-by-side
- **Vanilla RAG** — pure vector similarity baseline
- **Contexture** — entity + graph + adaptive scoring pipeline

---

## Quickstart

**Prerequisites:** [Ollama](https://ollama.ai/) running locally, Docker (for Neo4j).

```bash
# 1. Clone
git clone https://github.com/varshith145/Contexture.git
cd Contexture

# 2. Pull the required models into Ollama
ollama pull llama3.1:8b          # Contexture answer model
ollama pull qwen2.5:0.5b         # Vanilla RAG baseline model
ollama pull qwen2.5:7b           # Relation extraction model
ollama pull nomic-embed-text     # Embedding model

# 3. Start Neo4j
docker compose up -d

# 4. Set up Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 5. Configure credentials
cp .env.example .env
# Edit .env and set your NEO4J_PASSWORD

# 6. Start the backend
uvicorn main:app --reload --port 8000

# 7. Start the frontend (new terminal)
streamlit run frontend/app.py
```

| Service | URL |
|---------|-----|
| FastAPI Backend | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| Streamlit Frontend | http://localhost:8501 |
| Neo4j Browser | http://localhost:7474 |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                    │
│            (Compare · Vanilla RAG · Contexture)         │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP
┌──────────────────────▼──────────────────────────────────┐
│                   FastAPI Backend                        │
│                                                         │
│  /api/upload   → Parse → Chunk → Embed → Store          │
│  /api/ask      → Retrieve → Score → LLM Answer          │
│  /api/clear    → Wipe all stores                        │
│  /api/health   → Health check                           │
└────────┬──────────────────────┬──────────────────────────┘
         │                      │
   ┌─────▼─────┐          ┌────▼─────┐       ┌──────────┐
   │  ChromaDB  │          │  Neo4j   │       │  Ollama  │
   │  (vectors) │          │  (graph) │       │  (LLMs)  │
   └───────────┘          └──────────┘       └──────────┘
```

---

## Project Structure

```
Contexture/
├── main.py                          # FastAPI entrypoint — upload, ask, clear endpoints
├── config.py                        # Central configuration (models, scoring weights, paths)
├── services/
│   ├── parser.py                    # File parsing (TXT, PDF, DOCX, CSV)
│   ├── chunker.py                   # Text + CSV chunking with overlap
│   ├── embedder.py                  # Ollama embedding generation
│   ├── entity_extractor.py          # 5-pass entity extraction pipeline
│   ├── relation_extractor.py        # LLM-based relationship extraction
│   ├── query_classifier.py          # Query type classification
│   ├── chroma_store.py              # ChromaDB vector store operations
│   ├── neo4j_store.py               # Neo4j graph store operations
│   ├── retriever_vanilla.py         # Vanilla RAG retrieval pipeline
│   ├── retriever_kg.py              # Contexture retrieval pipeline
│   └── eval_logger.py               # Evaluation logging
├── frontend/
│   └── app.py                       # Streamlit UI — glassmorphic dark theme
├── test_data/                       # Sample documents for testing
├── docker-compose.yml               # Neo4j container
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment variable template
└── README.md
```

---

## Configuration

All configuration lives in `config.py`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ANSWER_MODEL` | `llama3.1:8b` | LLM for Contexture answers |
| `VANILLA_LLM` | `qwen2.5:0.5b` | Intentionally weaker model for vanilla baseline |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Character overlap between chunks |
| `KG_TOP_K` | `5` | Chunks returned by Contexture pipeline |
| `ALL_MATCH_BONUS` | `0.2` | Bonus when chunk matches ALL query entities |

### Adaptive Scoring Weights

Scoring weights adjust per query type to prioritize the most useful signal:

| Query Type | Entity Weight | Embedding Weight | Term Bonus |
|------------|:---:|:---:|:---:|
| Relational | 0.5 | 0.2 | 0.3 |
| Temporal | 0.3 | 0.2 | 0.3 |
| Definitional | 0.3 | 0.5 | 0.2 |
| Aggregate | 0.4 | 0.3 | 0.3 |
| General | 0.4 | 0.4 | 0.2 |

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL |
| `NEO4J_URI` | `neo4j://127.0.0.1:7687` | Neo4j Bolt URI |
| `NEO4J_USER` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | `changeme` | Neo4j password |
| `CHROMA_PATH` | `./chroma_data` | ChromaDB storage path |

---

## Entity Extraction Pipeline

Contexture uses a multi-pass entity extraction approach:

| Pass | Method | Scope |
|------|--------|-------|
| 1 | spaCy NER (`en_core_web_sm`) | General-purpose named entities |
| 2 | Static + dynamic keyword matching | Domain keywords (academic, technology, etc.) |
| 3 | Regex patterns | Temporal terms (semesters, dates) |
| 4 | Neo4j graph matching | Known entity names from the graph (query-time only) |
| 5 | Noun phrase extraction | Topic entities from question (query-time only) |

For CSV files, the system auto-discovers grouping columns and entity keywords before extraction begins.

---

## License

MIT

---

**Built by [Varshith Peddineni](https://github.com/varshith145)**
