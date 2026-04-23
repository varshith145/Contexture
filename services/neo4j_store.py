"""Neo4j storage — graph construction and querying with term-aware schema. PRD v2.0."""

from neo4j import GraphDatabase
from typing import List, Dict, Optional
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, EMBEDDING_DIM

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def init_schema():
    """Create constraints and indexes. Idempotent — safe to call on every startup."""
    with driver.session() as session:
        # Uniqueness constraints
        session.run(
            "CREATE CONSTRAINT doc_id IF NOT EXISTS "
            "FOR (d:Document) REQUIRE d.doc_id IS UNIQUE"
        )
        session.run(
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE"
        )
        session.run(
            "CREATE CONSTRAINT entity_name_type IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE (e.name, e.type) IS UNIQUE"
        )
        session.run(
            "CREATE CONSTRAINT term_name IF NOT EXISTS "
            "FOR (t:Term) REQUIRE t.name IS UNIQUE"
        )

        # Vector index for embedding-based search within Neo4j
        try:
            session.run(f"""
                CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS
                FOR (c:Chunk) ON (c.embedding)
                OPTIONS {{indexConfig: {{
                    `vector.dimensions`: {EMBEDDING_DIM},
                    `vector.similarity_function`: 'cosine'
                }}}}
            """)
        except Exception as e:
            print(f"[WARN] Vector index creation: {e}")

        # Text indexes for fast lookup
        try:
            session.run(
                "CREATE TEXT INDEX entity_name_text IF NOT EXISTS "
                "FOR (e:Entity) ON (e.name)"
            )
        except Exception as e:
            print(f"[WARN] Entity text index: {e}")

        try:
            session.run(
                "CREATE TEXT INDEX term_name_text IF NOT EXISTS "
                "FOR (t:Term) ON (t.name)"
            )
        except Exception as e:
            print(f"[WARN] Term text index: {e}")


def clear_all():
    """Delete all nodes and relationships."""
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")


def store_document(doc_id: str, filename: str, file_type: str, uploaded_at: str):
    """Create or update a Document node."""
    with driver.session() as session:
        session.run(
            "MERGE (d:Document {doc_id: $doc_id}) "
            "SET d.filename = $filename, d.file_type = $file_type, "
            "d.uploaded_at = $uploaded_at",
            doc_id=doc_id, filename=filename, file_type=file_type,
            uploaded_at=uploaded_at,
        )


def store_chunk(chunk: Dict, term_context: Optional[str] = None):
    """
    Create a Chunk node, link to Document.
    If term_context detected, create Term node + BELONGS_TO_TERM edge.
    """
    with driver.session() as session:
        session.run(
            "MATCH (d:Document {doc_id: $doc_id}) "
            "CREATE (c:Chunk {chunk_id: $chunk_id, text: $text, "
            "chunk_index: $chunk_index, embedding: $embedding, "
            "term_context: $term_context}) "
            "CREATE (d)-[:HAS_CHUNK]->(c)",
            doc_id=chunk["doc_id"],
            chunk_id=chunk["chunk_id"],
            text=chunk["text"],
            chunk_index=chunk["chunk_index"],
            embedding=chunk["embedding"],
            term_context=term_context or "",
        )

        # Create Term node and link chunk to it
        if term_context:
            session.run(
                "MERGE (t:Term {name: $term_name}) "
                "WITH t "
                "MATCH (c:Chunk {chunk_id: $chunk_id}) "
                "MERGE (c)-[:BELONGS_TO_TERM]->(t)",
                term_name=term_context,
                chunk_id=chunk["chunk_id"],
            )


def store_entity(entity: Dict, chunk_id: str, term_context: Optional[str] = None):
    """
    Create/merge Entity node, create MENTIONS edge from Chunk.
    If term_context exists, link Entity to Term via OCCURS_DURING.
    """
    with driver.session() as session:
        session.run(
            "MERGE (e:Entity {name: $name, type: $type}) "
            "WITH e "
            "MATCH (c:Chunk {chunk_id: $chunk_id}) "
            "MERGE (c)-[:MENTIONS]->(e)",
            name=entity["name"],
            type=entity["type"],
            chunk_id=chunk_id,
        )

        # Link entity to its term/semester
        if term_context:
            session.run(
                "MATCH (e:Entity {name: $name, type: $type}) "
                "MATCH (t:Term {name: $term_name}) "
                "MERGE (e)-[:OCCURS_DURING]->(t)",
                name=entity["name"],
                type=entity["type"],
                term_name=term_context,
            )


def store_relationship(source_name: str, relation: str, target_name: str):
    """Create a typed relationship between two Entity nodes."""
    with driver.session() as session:
        session.run(
            "MATCH (e1:Entity) WHERE toLower(e1.name) = toLower($source) "
            "MATCH (e2:Entity) WHERE toLower(e2.name) = toLower($target) "
            "MERGE (e1)-[r:RELATED_TO]->(e2) "
            "SET r.relation_type = $relation",
            source=source_name,
            target=target_name,
            relation=relation,
        )


def create_cooccurrence_relationships():
    """
    Create CO_OCCURS edges between entities in the same chunk.
    v2.0: edges carry a 'term' property. Cross-term = 'unknown'.
    """
    with driver.session() as session:
        # Same-term co-occurrences
        session.run("""
            MATCH (c:Chunk)-[:MENTIONS]->(e1:Entity),
                  (c)-[:MENTIONS]->(e2:Entity)
            WHERE e1 <> e2
              AND id(e1) < id(e2)
              AND c.term_context IS NOT NULL
              AND c.term_context <> ''
            MERGE (e1)-[:CO_OCCURS {term: c.term_context}]->(e2)
        """)

        # Unknown-term co-occurrences
        session.run("""
            MATCH (c:Chunk)-[:MENTIONS]->(e1:Entity),
                  (c)-[:MENTIONS]->(e2:Entity)
            WHERE e1 <> e2
              AND id(e1) < id(e2)
              AND (c.term_context IS NULL OR c.term_context = '')
            MERGE (e1)-[:CO_OCCURS {term: 'unknown'}]->(e2)
        """)


def get_all_entity_names() -> List[str]:
    """Return all entity names in the graph. Used for Pass 4 of question entity extraction."""
    with driver.session() as session:
        result = session.run("MATCH (e:Entity) RETURN DISTINCT e.name AS name")
        return [record["name"] for record in result]


def get_all_term_names() -> List[str]:
    """Return all Term node names in the graph. Used for general-purpose term matching."""
    with driver.session() as session:
        result = session.run("MATCH (t:Term) RETURN DISTINCT t.name AS name")
        return [record["name"] for record in result]


def search_by_entities(
    entity_names: List[str],
    term_filter: Optional[str] = None,
    top_k: int = 15,
) -> List[Dict]:
    """
    Find chunks that mention the given entities, with term-aware ordering.

    Strategy:
    1. Find entities matching query names (case-insensitive)
    2. 1-hop expansion via RELATED_TO and CO_OCCURS
    3. Find all Chunks mentioning those entities
    4. If term_filter: sort by term_match DESC, then match_count DESC
    5. Otherwise: sort by match_count DESC
    """
    lower_names = [n.lower() for n in entity_names]

    with driver.session() as session:
        if term_filter:
            result = session.run("""
                // Find matching entities
                MATCH (e:Entity)
                WHERE toLower(e.name) IN $entity_names
                WITH collect(DISTINCT e) AS direct_entities

                // 1-hop expansion
                UNWIND direct_entities AS de
                OPTIONAL MATCH (de)-[:RELATED_TO|CO_OCCURS]-(related:Entity)
                WITH direct_entities, collect(DISTINCT related) AS related_entities
                WITH [x IN direct_entities + related_entities WHERE x IS NOT NULL] AS all_entities

                // Find chunks mentioning these entities
                UNWIND all_entities AS ent
                MATCH (c:Chunk)-[:MENTIONS]->(ent)

                // Score: count matched entities + term bonus
                WITH c,
                     collect(DISTINCT ent.name) AS matched_entities,
                     CASE WHEN toLower(c.term_context) = toLower($term_filter)
                          THEN 1 ELSE 0 END AS term_match

                RETURN c.chunk_id AS chunk_id,
                       c.text AS text,
                       c.embedding AS embedding,
                       c.term_context AS term_context,
                       matched_entities,
                       size(matched_entities) AS entity_match_count,
                       term_match

                ORDER BY term_match DESC, entity_match_count DESC
                LIMIT $top_k
            """, entity_names=lower_names, term_filter=term_filter, top_k=top_k)
        else:
            result = session.run("""
                // Find matching entities
                MATCH (e:Entity)
                WHERE toLower(e.name) IN $entity_names
                WITH collect(DISTINCT e) AS direct_entities

                // 1-hop expansion
                UNWIND direct_entities AS de
                OPTIONAL MATCH (de)-[:RELATED_TO|CO_OCCURS]-(related:Entity)
                WITH direct_entities, collect(DISTINCT related) AS related_entities
                WITH [x IN direct_entities + related_entities WHERE x IS NOT NULL] AS all_entities

                // Find chunks mentioning these entities
                UNWIND all_entities AS ent
                MATCH (c:Chunk)-[:MENTIONS]->(ent)

                WITH c,
                     collect(DISTINCT ent.name) AS matched_entities

                RETURN c.chunk_id AS chunk_id,
                       c.text AS text,
                       c.embedding AS embedding,
                       c.term_context AS term_context,
                       matched_entities,
                       size(matched_entities) AS entity_match_count,
                       0 AS term_match

                ORDER BY entity_match_count DESC
                LIMIT $top_k
            """, entity_names=lower_names, top_k=top_k)

        chunks = []
        for record in result:
            chunks.append({
                "chunk_id": record["chunk_id"],
                "text": record["text"],
                "embedding": record["embedding"],
                "term_context": record["term_context"],
                "matched_entities": record["matched_entities"],
                "entity_match_count": record["entity_match_count"],
                "term_match": record["term_match"],
            })
        return chunks


def get_all_chunks() -> List[Dict]:
    """Return ALL chunks from Neo4j with their embeddings and term context.
    Used by KG-RAG when entity matching finds nothing — enables embedding-only scoring
    across graph chunks instead of falling back to vanilla."""
    with driver.session() as session:
        result = session.run("""
            MATCH (c:Chunk)
            OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity)
            WITH c, collect(DISTINCT e.name) AS entity_names
            RETURN c.chunk_id AS chunk_id,
                   c.text AS text,
                   c.embedding AS embedding,
                   c.term_context AS term_context,
                   entity_names
            ORDER BY c.chunk_index ASC
        """)
        chunks = []
        for record in result:
            chunks.append({
                "chunk_id": record["chunk_id"],
                "text": record["text"],
                "embedding": record["embedding"],
                "term_context": record["term_context"],
                "entity_names": record["entity_names"],
                "matched_entities": [],
                "entity_match_count": 0,
                "term_match": 0,
            })
        return chunks

