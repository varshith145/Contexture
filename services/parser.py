"""File parser — normalizes all file types into text. PRD v2.0."""

import os
import re
import csv
import fitz  # PyMuPDF
from docx import Document
from typing import Tuple

_URL_RE = re.compile(r'https?://\S+')
_SOURCE_RE = re.compile(r'\s*—?\s*source:\s*', re.IGNORECASE)


def _strip_noise(text: str) -> str:
    """Remove URLs and 'source:' tags from parsed text, preserving line structure."""
    cleaned_lines = []
    for line in text.split('\n'):
        line = _URL_RE.sub('', line)
        line = _SOURCE_RE.sub('', line)
        # Strip trailing dashes and whitespace left behind
        line = line.rstrip().rstrip('—').rstrip()
        if line:
            cleaned_lines.append(line)
    return '\n'.join(cleaned_lines)


def parse_file(file_path: str) -> Tuple[str, str, bool]:
    """
    Parse an uploaded file and extract raw text.

    Returns: (raw_text, file_type, is_tabular)
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        if not text.strip():
            raise ValueError("TXT file contains no text.")
        return _strip_noise(text), "txt", False

    elif ext == ".pdf":
        doc = fitz.open(file_path)
        pages = []
        for page in doc:
            text = page.get_text()
            if text.strip():
                pages.append(text)
        doc.close()
        if not pages:
            raise ValueError("PDF contains no extractable text (might be scanned/image-based).")
        return _strip_noise("\n\n".join(pages)), "pdf", False

    elif ext == ".docx":
        doc = Document(file_path)
        parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    parts.append(row_text)
        if not parts:
            raise ValueError("DOCX contains no extractable text.")
        return _strip_noise("\n".join(parts)), "docx", False

    elif ext == ".csv":
        return _parse_csv(file_path), "csv", True

    else:
        raise ValueError(
            f"Unsupported file type: {ext}. Supported: .txt, .pdf, .docx, .csv"
        )


def _parse_csv(file_path: str) -> str:
    """
    CSV parsing with canon_text support.
    Uses canon_text column if available, otherwise Key: Value format.
    Excludes canon_text from the Columns header line.
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        if not headers:
            raise ValueError("CSV file has no headers.")

        # Check for canon_text column
        canon_key = None
        for h in headers:
            if h.strip().lower() == "canon_text":
                canon_key = h
                break

        non_canon_headers = [h for h in headers if h != canon_key] if canon_key else headers
        lines = [f"Columns: {', '.join(non_canon_headers)}"]

        for row in reader:
            if canon_key and row.get(canon_key, "").strip():
                lines.append(row[canon_key].strip())
            else:
                parts = []
                for h in non_canon_headers:
                    val = row.get(h, "").strip()
                    if val:
                        parts.append(f"{h}: {val}")
                if parts:
                    lines.append(" | ".join(parts))

    if len(lines) <= 1:
        raise ValueError("CSV file has headers but no data rows.")

    return _strip_noise("\n".join(lines))
