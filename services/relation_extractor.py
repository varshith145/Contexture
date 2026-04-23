"""Relationship extraction — Qwen 2.5 7B structured JSON output. PRD v2.0."""

import json
import requests
from typing import List, Dict
from config import OLLAMA_BASE_URL, RELATION_MODEL, RELATION_TEMPERATURE, RELATION_MAX_TOKENS, OLLAMA_TIMEOUT

RELATION_PROMPT_TEMPLATE = """You are an entity relationship extractor. Given a text and a list of entities found in it, identify relationships between the entities.

RULES:
1. Only use relationships between entities from the provided list.
2. Only use these relationship types: USES, PART_OF, RELATED_TO, LOCATED_IN, CREATED_BY, ADVISES, TEACHES, BELONGS_TO, RUNS_ON, IMPLEMENTED_WITH, SCHEDULED_FOR, HAPPENS_BEFORE, HAPPENS_AFTER, OCCURS_DURING
3. Return a JSON array of objects with keys: "source", "relation", "target"
4. If no clear relationships exist, return an empty array: []
5. Do NOT invent entities that are not in the provided list.
6. Keep it factual — only extract relationships explicitly stated or strongly implied.

ENTITIES FOUND:
{entities}

TEXT:
{chunk_text}

Return ONLY a valid JSON array. No explanation, no markdown, no extra text.
"""

VALID_RELATION_TYPES = {
    "USES", "PART_OF", "RELATED_TO", "LOCATED_IN", "CREATED_BY",
    "ADVISES", "TEACHES", "BELONGS_TO", "RUNS_ON", "IMPLEMENTED_WITH",
    "SCHEDULED_FOR", "HAPPENS_BEFORE", "HAPPENS_AFTER", "OCCURS_DURING",
}


def extract_relationships(
    chunk_text: str,
    entities: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    """
    Extract relationships between entities in a chunk using Qwen 2.5 7B.
    Returns empty list on failure — never crashes the pipeline.
    """
    if len(entities) < 2:
        return []

    entity_strings = [f"{e['name']} ({e['type']})" for e in entities]
    entity_list_str = "\n".join(f"- {e}" for e in entity_strings)

    prompt = RELATION_PROMPT_TEMPLATE.format(
        entities=entity_list_str,
        chunk_text=chunk_text[:1500],
    )

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": RELATION_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": RELATION_TEMPERATURE,
                    "num_predict": RELATION_MAX_TOKENS,
                },
            },
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        raw_output = response.json()["response"].strip()

        # Handle markdown code fences
        if raw_output.startswith("```"):
            raw_output = raw_output.split("```")[1]
            if raw_output.startswith("json"):
                raw_output = raw_output[4:]
            raw_output = raw_output.strip()

        relationships = json.loads(raw_output)

        if not isinstance(relationships, list):
            return []

        # Validate
        entity_names_lower = {e["name"].lower() for e in entities}
        valid_relations = []
        for rel in relationships:
            if (
                isinstance(rel, dict)
                and "source" in rel
                and "relation" in rel
                and "target" in rel
                and rel["relation"] in VALID_RELATION_TYPES
                and rel["source"].lower() in entity_names_lower
                and rel["target"].lower() in entity_names_lower
            ):
                valid_relations.append(rel)

        return valid_relations

    except (json.JSONDecodeError, requests.RequestException, KeyError, Exception):
        return []
