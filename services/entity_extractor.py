"""
Entity extraction — general-purpose pipeline for any document type.
spaCy NER + static keywords + dynamic CSV keywords + term detection + Neo4j fuzzy match.
"""

import re
import csv
import spacy
from typing import List, Dict, Set, Optional, Tuple
from collections import Counter

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("[WARN] spaCy model not found. Run: python -m spacy download en_core_web_sm")
    nlp = None

# ─── Semester Patterns (regex) ────────────────────────────
TERM_PATTERNS = [
    r"(spring|fall|summer|winter)\s*\d{4}",
    r"(spring|fall|summer|winter)\s+semester\s*\d{4}",
]

# ─── Static Keyword Dictionaries ─────────────────────────
# These always run. Academic terms are harmless for non-academic data
# (they simply won't match).

ACADEMIC_KEYWORDS: Dict[str, str] = {
    "classes begin": "ACADEMIC_EVENT", "classes end": "ACADEMIC_EVENT",
    "classes start": "ACADEMIC_EVENT", "classes resume": "ACADEMIC_EVENT",
    "first day of classes": "ACADEMIC_EVENT", "last day of classes": "ACADEMIC_EVENT",
    "reading day": "ACADEMIC_EVENT", "reading days": "ACADEMIC_EVENT",
    "final exams": "ACADEMIC_EVENT", "final exam": "ACADEMIC_EVENT",
    "finals": "ACADEMIC_EVENT", "midterm": "ACADEMIC_EVENT",
    "midterm exams": "ACADEMIC_EVENT", "midterms": "ACADEMIC_EVENT",
    "commencement": "ACADEMIC_EVENT", "graduation": "ACADEMIC_EVENT",
    "graduate commencement": "ACADEMIC_EVENT",
    "undergraduate commencement": "ACADEMIC_EVENT",
    "convocation": "ACADEMIC_EVENT", "orientation": "ACADEMIC_EVENT",
    "registration": "ACADEMIC_EVENT",
    "add/drop": "ACADEMIC_EVENT", "add drop": "ACADEMIC_EVENT",
    "drop / add": "ACADEMIC_EVENT", "drop/add": "ACADEMIC_EVENT",
    "add/drop deadline": "ACADEMIC_EVENT",
    "friday schedule": "ACADEMIC_EVENT", "monday schedule": "ACADEMIC_EVENT",
    "grades due": "ACADEMIC_EVENT",
    "spring break": "BREAK", "fall break": "BREAK",
    "winter break": "BREAK", "summer break": "BREAK",
    "thanksgiving": "HOLIDAY", "thanksgiving break": "HOLIDAY",
    "labor day": "HOLIDAY", "memorial day": "HOLIDAY",
    "martin luther king": "HOLIDAY", "mlk day": "HOLIDAY",
    "independence day": "HOLIDAY", "presidents day": "HOLIDAY",
    "withdrawal deadline": "DEADLINE", "withdraw deadline": "DEADLINE",
    "withdrawal": "DEADLINE", "drop deadline": "DEADLINE",
    "tuition deadline": "DEADLINE", "payment deadline": "DEADLINE",
    "application deadline": "DEADLINE",
}

TECHNOLOGY_KEYWORDS: Dict[str, str] = {
    "fastapi": "TECHNOLOGY", "neo4j": "TECHNOLOGY", "chromadb": "TECHNOLOGY",
    "chroma": "TECHNOLOGY", "ollama": "TECHNOLOGY", "docker": "TECHNOLOGY",
    "python": "TECHNOLOGY", "typescript": "TECHNOLOGY", "javascript": "TECHNOLOGY",
    "streamlit": "TECHNOLOGY", "langchain": "TECHNOLOGY", "react": "TECHNOLOGY",
    "next.js": "TECHNOLOGY", "nextjs": "TECHNOLOGY", "pytorch": "TECHNOLOGY",
    "tensorflow": "TECHNOLOGY", "postgresql": "TECHNOLOGY", "mongodb": "TECHNOLOGY",
    "redis": "TECHNOLOGY", "kubernetes": "TECHNOLOGY", "aws": "TECHNOLOGY",
    "azure": "TECHNOLOGY", "gcp": "TECHNOLOGY", "tailwind": "TECHNOLOGY",
}

MODEL_KEYWORDS: Dict[str, str] = {
    "llama 3.1": "MODEL", "llama3.1": "MODEL", "llama": "MODEL",
    "qwen 2.5": "MODEL", "qwen2.5": "MODEL", "qwen": "MODEL",
    "gpt-4": "MODEL", "gpt-3.5": "MODEL", "nomic-embed-text": "MODEL",
    "bert": "MODEL",
}

CONCEPT_KEYWORDS: Dict[str, str] = {
    "rag": "CONCEPT", "knowledge graph": "CONCEPT", "vector search": "CONCEPT",
    "embedding": "CONCEPT", "chunking": "CONCEPT", "ner": "CONCEPT",
    "named entity recognition": "CONCEPT", "machine learning": "CONCEPT",
    "deep learning": "CONCEPT", "natural language processing": "CONCEPT",
    "nlp": "CONCEPT", "api": "CONCEPT", "backend": "CONCEPT",
    "frontend": "CONCEPT", "database": "CONCEPT",
}

# Merge all static keywords
STATIC_KEYWORDS: Dict[str, str] = {}
STATIC_KEYWORDS.update(ACADEMIC_KEYWORDS)
STATIC_KEYWORDS.update(TECHNOLOGY_KEYWORDS)
STATIC_KEYWORDS.update(MODEL_KEYWORDS)
STATIC_KEYWORDS.update(CONCEPT_KEYWORDS)

# Dynamic keywords — populated at upload time from CSV auto-discovery
_dynamic_keywords: Dict[str, str] = {}
_known_grouping_values: List[str] = []

RELEVANT_SPACY_TYPES: Set[str] = {
    "PERSON", "ORG", "GPE", "DATE", "PRODUCT", "EVENT",
    "FAC", "LOC", "WORK_OF_ART", "MONEY", "QUANTITY",
}


# ─── CSV Auto-Discovery ──────────────────────────────────

def discover_csv_entities(file_path: str) -> Tuple[Dict[str, str], List[str]]:
    """
    Analyze a CSV file to auto-discover entities and grouping columns.

    Grouping columns: few unique values relative to total rows (e.g., Term,
    Department, Category). Their values become Term nodes in Neo4j.

    Entity columns: values that look like named things. Their values become
    dynamic keywords for entity extraction.

    Returns:
        (dynamic_keywords, grouping_values)
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames
            if not headers:
                return {}, []

            column_values: Dict[str, List[str]] = {h: [] for h in headers}
            row_count = 0
            for row in reader:
                row_count += 1
                if row_count > 500:
                    break
                for h in headers:
                    val = row.get(h, "").strip()
                    if val:
                        column_values[h].append(val)

        if row_count == 0:
            return {}, []

        dynamic_kw: Dict[str, str] = {}
        grouping_values: List[str] = []

        for col_name in headers:
            if col_name.strip().lower() in ("canon_text", "id", "url", "source", "link"):
                continue

            values = column_values[col_name]
            if not values:
                continue

            unique_values = set(v.lower().strip() for v in values)
            unique_count = len(unique_values)
            total_count = len(values)

            # Skip columns where every value is unique (IDs, URLs)
            if unique_count >= total_count * 0.8:
                continue

            # Skip pure numeric columns
            numeric_count = sum(1 for v in values if _is_numeric(v))
            if numeric_count > total_count * 0.7:
                continue

            # Grouping column: few unique values (< 20% of rows or < 15 unique)
            is_grouping = unique_count < max(total_count * 0.2, 15)

            entity_type = col_name.strip().upper().replace(" ", "_")

            for val in unique_values:
                if len(val) > 1 and not _is_numeric(val):
                    dynamic_kw[val] = entity_type
                    if is_grouping:
                        grouping_values.append(val)

        grouping_values = list(set(grouping_values))

        print(f"[INFO] CSV auto-discovery: {len(dynamic_kw)} dynamic keywords, "
              f"{len(grouping_values)} grouping terms: {grouping_values[:10]}")

        return dynamic_kw, grouping_values

    except Exception as e:
        print(f"[WARN] CSV entity discovery failed: {e}")
        return {}, []


def _is_numeric(val: str) -> bool:
    """Check if a value is a number or date-like string."""
    val = val.strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        float(val)
        return True
    except ValueError:
        pass
    if re.match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$", val):
        return True
    if re.match(r"^\d{4}[/-]\d{1,2}[/-]\d{1,2}$", val):
        return True
    return False


def set_dynamic_context(keywords: Dict[str, str], grouping_values: List[str]):
    """
    Store dynamic keywords and grouping values discovered from CSV.
    Called by main.py after upload.
    """
    global _dynamic_keywords, _known_grouping_values
    _dynamic_keywords = keywords
    _known_grouping_values = grouping_values
    print(f"[INFO] Dynamic context set: {len(keywords)} keywords, "
          f"{len(grouping_values)} grouping values")


def get_known_grouping_values() -> List[str]:
    """Return grouping values discovered from CSV (used for term filtering)."""
    return list(_known_grouping_values)


# ─── Core Entity Extraction ──────────────────────────────

def extract_entities(text: str) -> List[Dict[str, str]]:
    """
    Extract entities from chunk text (upload-time).
    Pass 1: spaCy NER (general-purpose)
    Pass 2: Static + dynamic keyword matching
    Pass 3: Term/semester regex detection
    """
    entities = {}

    # Pass 1: spaCy NER
    if nlp is not None:
        doc = nlp(text[:100000])
        for ent in doc.ents:
            if ent.label_ in RELEVANT_SPACY_TYPES:
                name = ent.text.strip().lower()
                if len(name) > 1:
                    key = (name, ent.label_)
                    if key not in entities:
                        entities[key] = {"name": name, "type": ent.label_}

    # Pass 2: Keyword matching — static + dynamic (longest match first)
    text_lower = text.lower()
    all_keywords = {**STATIC_KEYWORDS, **_dynamic_keywords}
    sorted_keywords = sorted(all_keywords.keys(), key=len, reverse=True)
    matched_spans = []

    for keyword in sorted_keywords:
        if keyword in text_lower:
            already_covered = any(
                keyword in span and keyword != span for span in matched_spans
            )
            if not already_covered:
                key = (keyword, all_keywords[keyword])
                if key not in entities:
                    entities[key] = {"name": keyword, "type": all_keywords[keyword]}
                    matched_spans.append(keyword)

    # Pass 3: Term/semester detection via regex
    for pattern in TERM_PATTERNS:
        for m in re.finditer(pattern, text_lower):
            term_name = m.group(0).strip()
            key = (term_name, "TERM")
            if key not in entities:
                entities[key] = {"name": term_name, "type": "TERM"}

    return list(entities.values())


def extract_entities_from_question(
    question: str,
    known_entity_names: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """
    Extract entities from a user question (query-time).
    Passes 1-3 same as upload, plus:
    Pass 4: Fuzzy match against all known entity names in Neo4j.
    Pass 5: Extract noun phrases as candidate topic entities.

    Includes filtering to remove noise entities (too short, generic, stopwords).
    """
    # Noise words that should never be treated as entities in a question
    STOP_ENTITIES = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "it", "its", "this", "that", "these", "those", "what", "which",
        "who", "whom", "how", "when", "where", "why", "all", "each",
        "every", "both", "few", "more", "most", "other", "some", "such",
        "no", "not", "only", "own", "same", "than", "too", "very",
        "and", "but", "or", "nor", "so", "yet", "if", "then",
        "ed", "ai", "vs", "etc", "per", "via",
        "compare", "compared", "comparison", "about", "between",
        "much", "many", "did", "rate", "total", "year",
    }

    # Passes 1-3
    entities = extract_entities(question)
    found_names = {e["name"] for e in entities}

    # Pass 4: Match against known entities in the graph
    if known_entity_names:
        q_lower = question.lower()
        # Sort by length descending so longer matches take priority
        sorted_known = sorted(known_entity_names, key=len, reverse=True)
        for known_name in sorted_known:
            name_lower = known_name.lower().strip()
            # Skip very short names (< 3 chars) — they cause massive noise
            if len(name_lower) < 3:
                continue
            # Skip stopword entities
            if name_lower in STOP_ENTITIES:
                continue
            if name_lower in q_lower and name_lower not in found_names:
                entities.append({"name": name_lower, "type": "GRAPH_MATCHED"})
                found_names.add(name_lower)

    # Pass 5: Extract noun phrases from the question as topic entities
    # This catches domain terms like "heart failure", "CLABSI", "readmission rate"
    if nlp is not None:
        doc = nlp(question)
        for np_chunk in doc.noun_chunks:
            phrase = np_chunk.text.strip().lower()
            # Clean leading determiners/prepositions
            for prefix in ["the ", "a ", "an ", "this ", "that ", "their ", "its "]:
                if phrase.startswith(prefix):
                    phrase = phrase[len(prefix):]
            phrase = phrase.strip()
            if len(phrase) >= 3 and phrase not in found_names and phrase not in STOP_ENTITIES:
                entities.append({"name": phrase, "type": "NOUN_PHRASE"})
                found_names.add(phrase)

    # Final filter: remove any entities that are too short or are stopwords
    filtered = []
    for e in entities:
        name = e["name"].strip()
        if len(name) < 2:
            continue
        if name in STOP_ENTITIES:
            continue
        # Skip pure numbers like "30" but keep dates like "2025"
        if re.match(r'^\d{1,3}$', name):
            continue
        filtered.append(e)

    return filtered


def detect_term_context(text: str) -> Optional[str]:
    """
    Detect which grouping category/term a chunk belongs to.

    Checks:
    1. Dynamic grouping values (from CSV auto-discovery — works for any domain)
    2. Semester regex patterns (for academic data)

    Returns the most frequent term found, or None.
    """
    text_lower = text.lower()
    terms_found = []

    # Check dynamic grouping values first (general-purpose)
    for gv in _known_grouping_values:
        count = text_lower.count(gv.lower())
        if count > 0:
            terms_found.extend([gv.lower()] * count)

    # Check semester regex patterns (academic-specific, harmless otherwise)
    for pattern in TERM_PATTERNS:
        for m in re.finditer(pattern, text_lower):
            term = m.group(0).strip()
            # Only add if not already covered by dynamic values
            if term not in [t for t in terms_found]:
                terms_found.append(term)

    if len(terms_found) == 0:
        return None
    elif len(terms_found) == 1:
        return terms_found[0]
    else:
        counts = Counter(terms_found)
        return counts.most_common(1)[0][0]
