"""Query classifier + term extraction — rule-based, general-purpose."""

import re
from typing import Optional, List


def classify_query(question: str) -> str:
    """
    Classify question type using keyword rules.
    Returns one of: relational, temporal, definitional, aggregate, general.
    """
    q = question.lower()

    aggregate_keywords = [
        "how many", "average", "total", "count", "sum",
        "maximum", "minimum", "percentage", "median", "list all",
    ]
    for kw in aggregate_keywords:
        if kw in q:
            return "aggregate"

    temporal_keywords = [
        "when does", "when do", "when is", "when are",
        "before", "after", "between", "day after", "day before",
        "happens next", "happens before", "happens after",
        "date", "schedule", "deadline", "start date", "end date",
        "the day", "what day", "which day",
        "sequence", "timeline", "next event", "previous event",
    ]
    for kw in temporal_keywords:
        if kw in q:
            return "temporal"

    relational_keywords = [
        "related to", "connected", "uses", "part of", "who",
        "which", "between", "advisor", "department", "belong",
        "associated", "relationship", "linked", "depends on",
        "built with", "runs on", "implemented", "what does",
        "who does", "where does", "managed by", "reports to",
    ]
    for kw in relational_keywords:
        if kw in q:
            return "relational"

    definitional_keywords = [
        "what is", "define", "explain", "describe",
        "tell me about", "overview", "meaning of",
    ]
    for kw in definitional_keywords:
        if kw in q:
            return "definitional"

    return "general"


def extract_term_from_question(
    question: str,
    known_terms: Optional[List[str]] = None,
) -> Optional[str]:
    """
    Detect a term/grouping reference in a question.

    Strategy:
    1. Check against known terms from Neo4j (general-purpose)
    2. Fall back to semester regex (academic-specific)

    Returns the matched term string or None.
    """
    q_lower = question.lower()

    # Strategy 1: Match against known terms from the graph (works for any domain)
    if known_terms:
        # Sort by length descending so "spring 2026" matches before "spring"
        sorted_terms = sorted(known_terms, key=len, reverse=True)
        for term in sorted_terms:
            if term.lower() in q_lower:
                return term.lower()

    # Strategy 2: Semester regex fallback (for academic data)
    semester_patterns = [
        r"(spring|fall|summer|winter)\s+semester\s*\d{4}",
        r"(spring|fall|summer|winter)\s*\d{4}",
    ]
    for pattern in semester_patterns:
        match = re.search(pattern, q_lower)
        if match:
            return match.group(0).strip()

    return None
