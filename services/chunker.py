"""Chunking — fixed-size for prose, row-based with overlap for CSV. PRD v2.0."""

import uuid
from typing import List, Dict
from config import CHUNK_SIZE, CHUNK_OVERLAP, CSV_ROWS_PER_CHUNK, CSV_ROW_OVERLAP, MIN_CHUNK_LENGTH


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict]:
    """
    Fixed-size character chunking with overlap for prose documents.
    Discards tiny trailing chunks shorter than MIN_CHUNK_LENGTH.
    """
    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_content = text[start:end]

        # Don't create tiny trailing chunks
        if len(chunk_content.strip()) < MIN_CHUNK_LENGTH and chunk_index > 0:
            break

        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc_id,
            "chunk_index": chunk_index,
            "text": chunk_content,
            "start_char": start,
            "end_char": end,
        })

        if end >= len(text):
            break

        start += chunk_size - overlap
        chunk_index += 1

    return chunks


def chunk_csv(
    text: str,
    doc_id: str,
    rows_per_chunk: int = CSV_ROWS_PER_CHUNK,
    row_overlap: int = CSV_ROW_OVERLAP,
) -> List[Dict]:
    """
    Row-based chunking with overlap for CSV. Header prepended to every chunk.
    """
    lines = text.strip().split("\n")
    if len(lines) < 2:
        return [{
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc_id,
            "chunk_index": 0,
            "text": text,
            "start_char": 0,
            "end_char": len(text),
        }]

    header_line = lines[0]
    data_lines = lines[1:]

    chunks = []
    chunk_index = 0
    start = 0

    while start < len(data_lines):
        end = min(start + rows_per_chunk, len(data_lines))
        batch = data_lines[start:end]
        chunk_content = header_line + "\n" + "\n".join(batch)

        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc_id,
            "chunk_index": chunk_index,
            "text": chunk_content,
            "start_char": start,
            "end_char": start + len(batch),
        })

        if end >= len(data_lines):
            break

        start += rows_per_chunk - row_overlap
        chunk_index += 1

    return chunks
