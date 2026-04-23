"""
Evaluation logger — log every query and result to JSONL for analysis.
"""

import os
import json
from datetime import datetime
from typing import Dict
from config import EVAL_LOG_PATH


def log_evaluation(question: str, result: Dict) -> None:
    """
    Log a query and its result to the evaluation JSONL file.

    Args:
        question: The user's question.
        result: The result dict from a retriever (contains answer, chunks, mode, etc.).
    """
    os.makedirs(os.path.dirname(EVAL_LOG_PATH), exist_ok=True)

    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "question": question,
        "mode": result.get("mode", "unknown"),
        "query_type": result.get("query_type", "unknown"),
        "entities_found": result.get("entities_found", []),
        "num_chunks": len(result.get("chunks", [])),
        "answer": result.get("answer", ""),
        "chunk_ids": [
            c.get("chunk_id", "") for c in result.get("chunks", [])
        ],
    }

    with open(EVAL_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")
