"""Central configuration — every magic number lives here. PRD v2.0."""

import os

# ─── Ollama ───────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
ANSWER_MODEL = "llama3.1:8b"
ANSWER_LLM = ANSWER_MODEL  # backward compat alias — used by GraphRAG
VANILLA_LLM = "qwen2.5:0.5b"  # intentionally weaker model for vanilla baseline
RELATION_MODEL = "qwen2.5:7b"
RELATION_LLM = RELATION_MODEL  # backward compat alias
EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_DIM = 768

# ─── Chunking ─────────────────────────────────────────────
CHUNK_SIZE = 1000          # characters per chunk (prose)
CHUNK_OVERLAP = 200        # character overlap between chunks (prose)
CSV_ROWS_PER_CHUNK = 10    # data rows per chunk (CSV)
CSV_ROW_OVERLAP = 2        # overlapping rows between CSV chunks
MIN_CHUNK_LENGTH = 50      # discard trailing chunks shorter than this

# ─── Neo4j ────────────────────────────────────────────────
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "changeme")

# ─── ChromaDB ─────────────────────────────────────────────
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_data")
CHROMA_COLLECTION = "chunks"

# ─── Retrieval ────────────────────────────────────────────
TOP_K = 5
VANILLA_TOP_K = 1
KG_TOP_K = 5
KG_CANDIDATE_MULTIPLIER = 3  # fetch 3x top_k from graph, then rerank

# ─── Adaptive Scoring Weights (per query type) ───────────
# Keys: entity, embedding, term_bonus
SCORING_WEIGHTS = {
    "relational":   {"entity": 0.5, "embedding": 0.2, "term_bonus": 0.3},
    "temporal":     {"entity": 0.3, "embedding": 0.2, "term_bonus": 0.3},
    "definitional": {"entity": 0.3, "embedding": 0.5, "term_bonus": 0.2},
    "aggregate":    {"entity": 0.4, "embedding": 0.3, "term_bonus": 0.3},
    "general":      {"entity": 0.4, "embedding": 0.4, "term_bonus": 0.2},
}
ALL_MATCH_BONUS = 0.2  # bonus when chunk matches ALL query entities

# ─── LLM Generation ──────────────────────────────────────
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 500
RELATION_TEMPERATURE = 0.1
RELATION_MAX_TOKENS = 500
OLLAMA_TIMEOUT = 120  # seconds

# ─── Paths ────────────────────────────────────────────────
UPLOAD_DIR = "./uploads"
LOG_DIR = "./logs"
EVAL_LOG_PATH = "./logs/eval_log.jsonl"
