"""Load the curated exercise knowledge graph into Neo4j (idempotent MERGEs) + a vector index.

    uv run python scripts/seed_neo4j.py [--wipe]

Read the Cypher below - it's the best way to learn the model:
  (:Exercise)-[:TARGETS]->(:Muscle)-[:PART_OF]->(:BodyRegion)
  (:Exercise)-[:REQUIRES]->(:Equipment)
  (:Exercise)-[:AGGRAVATES|SAFE_FOR|REHAB_FOR]->(:Injury)-[:AFFECTS]->(:BodyRegion)
  (:Exercise)-[:ALTERNATIVE_TO]->(:Exercise)
  (:ClassType)-[:FEATURES]->(:Exercise)
Every node also gets the :Entity label + description + embedding for vector lookup.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, settings  # noqa: E402
from app.graph_store import run  # noqa: E402
from app.llm import embeddings  # noqa: E402

CONSTRAINTS = [
    f"CREATE CONSTRAINT {lbl.lower()}_name IF NOT EXISTS FOR (n:{lbl}) REQUIRE n.name IS UNIQUE"
    for lbl in ("Exercise", "Muscle", "BodyRegion", "Injury", "Equipment", "ClassType")
]

LOAD = [
    ("regions", "UNWIND $rows AS name MERGE (r:BodyRegion:Entity {name: name}) "
                "SET r.description = name + ' body region'"),
    ("muscles", "UNWIND $rows AS row MERGE (m:Muscle:Entity {name: row.name}) "
                "SET m.description = row.name + ' muscle group (' + row.region + ')' "
                "WITH m, row MATCH (r:BodyRegion {name: row.region}) MERGE (m)-[:PART_OF]->(r)"),
    ("equipment", "UNWIND $rows AS name MERGE (e:Equipment:Entity {name: name}) "
                  "SET e.description = name + ' (equipment)'"),
    ("injuries", "UNWIND $rows AS row MERGE (i:Injury:Entity {name: row.name}) "
                 "SET i.description = row.description "
                 "WITH i, row MATCH (r:BodyRegion {name: row.region}) MERGE (i)-[:AFFECTS]->(r)"),
    ("exercises", """
        UNWIND $rows AS row
        MERGE (e:Exercise:Entity {name: row.name})
        SET e.level = row.level, e.description = row.description
        WITH e, row
        CALL (e, row) { UNWIND row.targets AS t MATCH (m:Muscle {name: t}) MERGE (e)-[:TARGETS]->(m) }
        CALL (e, row) { UNWIND row.requires AS q MATCH (x:Equipment {name: q}) MERGE (e)-[:REQUIRES]->(x) }
        CALL (e, row) { UNWIND coalesce(row.aggravates, []) AS a MATCH (i:Injury {name: a}) MERGE (e)-[:AGGRAVATES]->(i) }
        CALL (e, row) { UNWIND coalesce(row.safe_for, []) AS s MATCH (i:Injury {name: s}) MERGE (e)-[:SAFE_FOR]->(i) }
    """),
    ("alternatives", "UNWIND $rows AS p MATCH (a:Exercise {name: p[0]}), (b:Exercise {name: p[1]}) "
                     "MERGE (a)-[:ALTERNATIVE_TO]->(b)"),
    ("rehab", "UNWIND $rows AS p MATCH (e:Exercise {name: p[0]}), (i:Injury {name: p[1]}) "
              "MERGE (e)-[:REHAB_FOR]->(i)"),
    ("class_types", """
        UNWIND $rows AS row
        MERGE (c:ClassType:Entity {name: row.name}) SET c.description = row.description
        WITH c, row UNWIND row.features AS f MATCH (e:Exercise {name: f}) MERGE (c)-[:FEATURES]->(e)
    """),
]

VECTOR_INDEX = f"""
CREATE VECTOR INDEX entity_embedding IF NOT EXISTS FOR (n:Entity) ON (n.embedding)
OPTIONS {{indexConfig: {{`vector.dimensions`: {settings.embedding_dims}, `vector.similarity_function`: 'cosine'}}}}
"""


def main(wipe: bool) -> None:
    data = json.loads((DATA_DIR / "graph" / "graph_data.json").read_text())
    if wipe:
        run("MATCH (n:Entity) DETACH DELETE n")
        print("Wiped :Entity nodes")
    for c in CONSTRAINTS:
        run(c)
    for key, cypher in LOAD:
        run(cypher, rows=data[key])
        print(f"loaded {key}: {len(data[key])}")

    # embeddings for fuzzy entry points ("pain behind my kneecap" -> knee pain)
    nodes = run("MATCH (n:Entity) RETURN elementId(n) AS id, [l IN labels(n) WHERE l <> 'Entity'][0] AS label, "
                "n.name AS name, n.description AS description")
    texts = [f"{n['label']}: {n['name']}. {n['description'] or ''}" for n in nodes]
    vecs = embeddings().embed_documents(texts)
    run("UNWIND $rows AS row MATCH (n) WHERE elementId(n) = row.id "
        "CALL db.create.setNodeVectorProperty(n, 'embedding', row.vec)",
        rows=[{"id": n["id"], "vec": v} for n, v in zip(nodes, vecs)])
    run(VECTOR_INDEX)
    run("CALL db.awaitIndexes(60)")

    counts = run("MATCH (n:Entity) RETURN [l IN labels(n) WHERE l <> 'Entity'][0] AS label, count(*) AS n ORDER BY label")
    rels = run("MATCH (:Entity)-[r]->(:Entity) RETURN type(r) AS rel, count(*) AS n ORDER BY rel")
    print("nodes:", {c["label"]: c["n"] for c in counts})
    print("rels: ", {r["rel"]: r["n"] for r in rels})
    sample = run("MATCH (e:Exercise)-[:AGGRAVATES]->(:Injury {name:'knee pain'}) "
                 "OPTIONAL MATCH (e)-[:ALTERNATIVE_TO]-(alt) WHERE NOT (alt)-[:AGGRAVATES]->(:Injury {name:'knee pain'}) "
                 "RETURN e.name AS avoid, collect(alt.name) AS try_instead")
    print("sample (knee pain):", sample)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wipe", action="store_true", help="delete existing :Entity nodes first")
    main(ap.parse_args().wipe)
