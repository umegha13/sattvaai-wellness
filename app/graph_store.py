"""Neo4j access: the curated exercise / muscle / injury / equipment / class-type knowledge graph.

Two ways the agents use it:
  * fixed, parameterised Cypher (workout planner tools)      -> predictable
  * LLM-generated Cypher via GraphCypherQAChain (coach)     -> flexible
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.config import settings
from app.llm import embeddings, require, router_model, chat_model

SCHEMA_HINT = """
Node labels (all also carry :Entity with name, description, embedding):
  (:Exercise {name, level, description}) (:Muscle {name}) (:BodyRegion {name})
  (:Injury {name, description}) (:Equipment {name}) (:ClassType {name, description})
Relationships:
  (:Exercise)-[:TARGETS]->(:Muscle)-[:PART_OF]->(:BodyRegion)
  (:Exercise)-[:REQUIRES]->(:Equipment)
  (:Exercise)-[:AGGRAVATES]->(:Injury)        exercise is risky for that injury
  (:Exercise)-[:SAFE_FOR]->(:Injury)          exercise is generally tolerated with that injury
  (:Exercise)-[:REHAB_FOR]->(:Injury)         exercise is commonly used in rehab for that injury
  (:Exercise)-[:ALTERNATIVE_TO]->(:Exercise)  similar movement pattern (treat as undirected)
  (:Injury)-[:AFFECTS]->(:BodyRegion)
  (:ClassType)-[:FEATURES]->(:Exercise)
All names are lowercase, e.g. 'knee pain', 'acl injury', 'lower back pain', 'rotator cuff injury'.
"""


@lru_cache
def driver():
    require(settings.has_neo4j, "NEO4J_URI / NEO4J_PASSWORD")
    from neo4j import GraphDatabase

    d = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_username, settings.neo4j_password))
    d.verify_connectivity()
    return d


def run(cypher: str, **params) -> list[dict[str, Any]]:
    records, _, _ = driver().execute_query(cypher, params, database_=settings.neo4j_database)
    return [r.data() for r in records]


# ------------------------------------------------------------- fixed queries (workout planner)
SAFE_EXERCISES = """
MATCH (e:Exercise)-[:TARGETS]->(m:Muscle)-[:PART_OF]->(r:BodyRegion)
WHERE $focus = '' OR m.name = $focus OR r.name = $focus
WITH DISTINCT e
WHERE NOT EXISTS { MATCH (e)-[:AGGRAVATES]->(i:Injury) WHERE i.name IN $injuries }
  AND ALL(eq IN [(e)-[:REQUIRES]->(q:Equipment) | q.name] WHERE eq IN $equipment OR eq = 'bodyweight')
  AND ($level = '' OR e.level = $level OR e.level = 'beginner'
       OR ($level = 'advanced' AND e.level = 'intermediate'))
OPTIONAL MATCH (e)-[:SAFE_FOR]->(s:Injury) WHERE s.name IN $injuries
RETURN e.name AS exercise, e.level AS level, e.description AS description,
       [(e)-[:TARGETS]->(t) | t.name] AS targets,
       [(e)-[:REQUIRES]->(q) | q.name] AS equipment,
       collect(DISTINCT s.name) AS explicitly_safe_for
ORDER BY size(explicitly_safe_for) DESC, exercise
"""

EXCLUDED_EXERCISES = """
MATCH (e:Exercise)-[:AGGRAVATES]->(i:Injury) WHERE i.name IN $injuries
MATCH (e)-[:TARGETS]->(m:Muscle)-[:PART_OF]->(r:BodyRegion)
WHERE $focus = '' OR m.name = $focus OR r.name = $focus
RETURN DISTINCT e.name AS exercise, collect(DISTINCT i.name) AS aggravates
"""

ALTERNATIVES = """
MATCH (e:Exercise {name: $exercise})-[:ALTERNATIVE_TO]-(alt:Exercise)
WHERE NOT EXISTS { MATCH (alt)-[:AGGRAVATES]->(i:Injury) WHERE i.name IN $injuries }
RETURN alt.name AS alternative, alt.description AS description,
       [(alt)-[:TARGETS]->(t) | t.name] AS targets,
       [(alt)-[:REQUIRES]->(q) | q.name] AS equipment
"""

REHAB = """
MATCH (e:Exercise)-[:REHAB_FOR]->(i:Injury {name: $injury})
RETURN e.name AS exercise, e.description AS description, [(e)-[:REQUIRES]->(q) | q.name] AS equipment
"""

CLASSES_FOR_INJURIES = """
MATCH (c:ClassType)
OPTIONAL MATCH (c)-[:FEATURES]->(e:Exercise)-[:AGGRAVATES]->(i:Injury) WHERE i.name IN $injuries
WITH c, collect(DISTINCT e.name) AS risky
RETURN c.name AS class_type, c.description AS description, risky AS risky_exercises,
       size(risky) = 0 AS suitable
ORDER BY suitable DESC, size(risky)
"""

SUBGRAPH = """
MATCH (n:Entity) WHERE n.name IN $names
OPTIONAL MATCH (n)-[r]-(m:Entity)
WHERE type(r) IN $rel_types
RETURN n.name AS source, labels(n) AS source_labels, type(r) AS rel, startNode(r) = n AS outgoing,
       m.name AS target, labels(m) AS target_labels
LIMIT $limit
"""

ENTITY_SEARCH = """
CALL db.index.vector.queryNodes('entity_embedding', $k, $embedding) YIELD node, score
RETURN [l IN labels(node) WHERE l <> 'Entity'][0] AS label, node.name AS name,
       node.description AS description, round(score, 3) AS score
"""


def safe_exercises(focus: str, injuries: list[str], equipment: list[str], level: str = "") -> list[dict]:
    return run(SAFE_EXERCISES, focus=focus.lower().strip(), injuries=[i.lower() for i in injuries],
               equipment=[e.lower() for e in equipment], level=level.lower())


def excluded_exercises(focus: str, injuries: list[str]) -> list[dict]:
    return run(EXCLUDED_EXERCISES, focus=focus.lower().strip(), injuries=[i.lower() for i in injuries])


def alternatives(exercise: str, injuries: list[str]) -> list[dict]:
    return run(ALTERNATIVES, exercise=exercise.lower(), injuries=[i.lower() for i in injuries])


def rehab(injury: str) -> list[dict]:
    return run(REHAB, injury=injury.lower())


def classes_for_injuries(injuries: list[str]) -> list[dict]:
    return run(CLASSES_FOR_INJURIES, injuries=[i.lower() for i in injuries])


def entity_search(text: str, k: int = 5) -> list[dict]:
    return run(ENTITY_SEARCH, k=k, embedding=embeddings().embed_query(text))


DEFAULT_RELS = ["TARGETS", "AGGRAVATES", "SAFE_FOR", "REHAB_FOR", "ALTERNATIVE_TO", "FEATURES", "AFFECTS",
                "REQUIRES", "PART_OF"]


def subgraph(names: list[str], rel_types: list[str] | None = None, limit: int = 150) -> dict[str, list]:
    """Nodes/edges around the given entity names, for the UI graph view."""
    rows = run(SUBGRAPH, names=[n.lower() for n in names], rel_types=rel_types or DEFAULT_RELS, limit=limit)
    nodes: dict[str, str] = {}
    edges = set()
    for r in rows:
        nodes[r["source"]] = _label(r["source_labels"])
        if r["target"]:
            nodes[r["target"]] = _label(r["target_labels"])
            a, b = (r["source"], r["target"]) if r["outgoing"] else (r["target"], r["source"])
            edges.add((a, r["rel"], b))
    return {"nodes": [{"id": k, "label": v} for k, v in nodes.items()],
            "edges": [{"source": a, "rel": rel, "target": b} for a, rel, b in sorted(edges)]}


def _label(labels: list[str]) -> str:
    return next((x for x in labels if x != "Entity"), "Entity")


# ------------------------------------------------------------- text-to-Cypher (coach)
CYPHER_PROMPT_TEMPLATE = """You write Cypher for a Neo4j fitness knowledge graph.
{schema}

Rules:
- Use only the labels, relationship types and properties listed above.
- Match names case-insensitively with toLower() and prefer exact lowercase names from the schema hint.
- ALTERNATIVE_TO is symmetric: match it without direction, e.g. (a)-[:ALTERNATIVE_TO]-(b).
- Return names (and short descriptions where useful), never whole nodes or embeddings. LIMIT 25.
- Read-only queries only.

Question: {question}
Cypher:"""


def cypher_prompt():
    """Our hand-written semantic hint + the introspected schema ({schema} is filled by the chain)."""
    from langchain_core.prompts import PromptTemplate

    # SCHEMA_HINT contains Cypher property maps like {name, level}: escape them so the template
    # doesn't read them as variables.
    hint = SCHEMA_HINT.replace("{", "{{").replace("}", "}}")
    return PromptTemplate(
        input_variables=["schema", "question"],
        template=CYPHER_PROMPT_TEMPLATE.replace("{schema}", hint + "\nIntrospected schema:\n{schema}"),
    )


@lru_cache
def cypher_qa_chain():
    from langchain_neo4j import GraphCypherQAChain, Neo4jGraph

    graph = Neo4jGraph(
        url=settings.neo4j_uri, username=settings.neo4j_username, password=settings.neo4j_password,
        database=settings.neo4j_database, refresh_schema=True,  # introspected schema feeds validate_cypher
    )
    return GraphCypherQAChain.from_llm(
        cypher_llm=chat_model(),
        qa_llm=router_model(),
        graph=graph,
        cypher_prompt=cypher_prompt(),
        validate_cypher=True,
        return_intermediate_steps=True,
        allow_dangerous_requests=True,  # read-only demo graph; the prompt forbids writes
        top_k=25,
    )


def graph_qa(question: str) -> dict[str, Any]:
    out = cypher_qa_chain().invoke({"query": question})
    steps = out.get("intermediate_steps", [])
    cypher = next((s.get("query") for s in steps if "query" in s), "")
    context = next((s.get("context") for s in steps if "context" in s), [])
    return {"answer": out.get("result", ""), "cypher": cypher, "context": context}
