"""OPTIONAL learning extra: build a graph from TEXT with LLMGraphTransformer and compare it to the
curated one. Extracted nodes get the label prefix via a separate database or the :Extracted label.

    uv run python scripts/ingest_llm_graph.py

Then in Neo4j Browser compare:
    MATCH (n:Extracted)-[r]->(m) RETURN n, r, m LIMIT 100
    MATCH (n:Entity)-[r]->(m:Entity) RETURN n, r, m LIMIT 100
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document  # noqa: E402

from app.config import settings  # noqa: E402
from app.llm import chat_model  # noqa: E402
from scripts.ingest_pinecone import exercise_docs  # noqa: E402


def main() -> None:
    from langchain_experimental.graph_transformers import LLMGraphTransformer  # pip install langchain-experimental
    from langchain_neo4j import Neo4jGraph

    graph = Neo4jGraph(url=settings.neo4j_uri, username=settings.neo4j_username,
                       password=settings.neo4j_password, database=settings.neo4j_database)
    transformer = LLMGraphTransformer(
        llm=chat_model(),
        allowed_nodes=["Exercise", "Muscle", "Injury", "Equipment", "ClassType"],
        allowed_relationships=["TARGETS", "REQUIRES", "AGGRAVATES", "SAFE_FOR", "REHAB_FOR", "ALTERNATIVE_TO",
                               "FEATURES"],
    )
    docs = [Document(page_content=d["text"]) for d in exercise_docs()]
    graph_docs = transformer.convert_to_graph_documents(docs)
    for gd in graph_docs:
        for n in gd.nodes:
            n.type = f"Extracted{n.type}"  # keep separate from the curated graph
    graph.add_graph_documents(graph_docs, baseEntityLabel=False, include_source=False)
    graph.query("MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH 'Extracted') SET n:Extracted")
    print(graph.query("MATCH (n:Extracted) RETURN count(n) AS nodes"))
    print(graph.query("MATCH (:Extracted)-[r]->(:Extracted) RETURN type(r) AS rel, count(*) AS n"))


if __name__ == "__main__":
    main()
