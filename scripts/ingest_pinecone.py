"""Build the Pinecone knowledge index (hybrid: dense embeddinggemma vectors via Ollama + BM25 sparse vectors).

    uv run python scripts/ingest_pinecone.py [--recreate]
    uv run python scripts/ingest_pinecone.py --dump [DIR]   # write docs to disk only, no Pinecone/Ollama

Namespaces:
  nutrition      recipes (macros/allergens/diet computed from foods.csv) + nutrition guides
  exercise-docs  prose rendering of the exercise graph - the "plain RAG" baseline for evals
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, NS_EXERCISE_DOCS, NS_RECIPES, settings  # noqa: E402
from app.llm import embeddings  # noqa: E402
from app.nutrition import recipes  # noqa: E402
from app.rag import BM25_PATH, pinecone_client  # noqa: E402


def recipe_docs() -> list[dict]:
    docs = []
    for r in recipes():
        m = r["macros"]
        ingredients = ", ".join(f"{i['grams']}g {i['food']}" for i in r["ingredients"])
        text = (
            f"{r['name']} ({r['meal_type']}). Tags: {', '.join(r['tags'])}. Diet: {', '.join(r['diet'])}. "
            f"Allergens: {', '.join(r['allergens']) or 'none'}.\nIngredients: {ingredients}.\n"
            f"Per serving: {m['kcal']:.0f} kcal, {m['protein_g']:.0f} g protein, {m['carbs_g']:.0f} g carbs, "
            f"{m['fat_g']:.0f} g fat.\nMethod: {r['method']}"
        )
        docs.append({"id": r["id"], "text": text, "metadata": {
            "title": r["name"], "doc_type": "recipe", "meal_type": r["meal_type"],
            "diet": r["diet"], "allergens": r["allergens"] or ["none"], "tags": r["tags"],
            "calories": m["kcal"], "protein_g": m["protein_g"],
        }})
    return docs


def guide_docs() -> list[dict]:
    docs = []
    for p in sorted((DATA_DIR / "nutrition").glob("*.md")):
        raw = p.read_text()
        title = raw.splitlines()[0].lstrip("# ").strip()
        diet_line = re.search(r"^diet:\s*(.+)$", raw, re.M)
        diets = [d.strip() for d in diet_line.group(1).split(",")] if diet_line else ["all"]
        body = re.sub(r"^diet:.*$", "", raw, flags=re.M).strip()
        docs.append({"id": f"guide-{p.stem}", "text": body, "metadata": {
            "title": title, "doc_type": "guide", "diet": diets, "allergens": ["none"]}})
    return docs


def exercise_docs() -> list[dict]:
    g = json.loads((DATA_DIR / "graph" / "graph_data.json").read_text())
    alts: dict[str, set] = {}
    for a, b in g["alternatives"]:
        alts.setdefault(a, set()).add(b)
        alts.setdefault(b, set()).add(a)
    rehab: dict[str, list] = {}
    for e, i in g["rehab"]:
        rehab.setdefault(e, []).append(i)
    docs = []
    for e in g["exercises"]:
        parts = [f"{e['name'].title()}: {e['description']} Level: {e['level']}.",
                 f"Works: {', '.join(e['targets'])}. Equipment: {', '.join(e['requires'])}."]
        if e.get("aggravates"):
            parts.append(f"May aggravate: {', '.join(e['aggravates'])}.")
        if e.get("safe_for"):
            parts.append(f"Usually tolerated with: {', '.join(e['safe_for'])}.")
        if e["name"] in rehab:
            parts.append(f"Used in rehab for: {', '.join(rehab[e['name']])}.")
        if e["name"] in alts:
            parts.append(f"Similar exercises: {', '.join(sorted(alts[e['name']]))}.")
        docs.append({"id": f"ex-{e['name'].replace(' ', '-')}", "text": " ".join(parts),
                     "metadata": {"title": e["name"], "doc_type": "exercise"}})
    for i in g["injuries"]:
        docs.append({"id": f"inj-{i['name'].replace(' ', '-')}", "text": f"{i['name'].title()}: {i['description']}",
                     "metadata": {"title": i["name"], "doc_type": "injury"}})
    for c in g["class_types"]:
        docs.append({"id": f"class-{c['name']}", "text": f"{c['name'].title()} class: {c['description']} "
                     f"Typical exercises: {', '.join(c['features'])}.",
                     "metadata": {"title": c["name"], "doc_type": "class"}})
    return docs


def ensure_index(recreate: bool):
    from pinecone import ServerlessSpec

    pc = pinecone_client()
    names = [i["name"] for i in pc.list_indexes()]
    if recreate and settings.pinecone_index in names:
        pc.delete_index(settings.pinecone_index)
        names.remove(settings.pinecone_index)
    if settings.pinecone_index not in names:
        print(f"Creating index {settings.pinecone_index} (dotproduct, {settings.embedding_dims}d)")
        pc.create_index(
            name=settings.pinecone_index, dimension=settings.embedding_dims, metric="dotproduct",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
        while not pc.describe_index(settings.pinecone_index).status["ready"]:
            time.sleep(2)
    return pc.Index(settings.pinecone_index)


def dump(corpora: dict[str, list[dict]], out: Path) -> None:
    """One markdown file per record (exactly the text + metadata that would be upserted)."""
    for ns, docs in corpora.items():
        d = out / ns
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.md"):
            old.unlink()
        for doc in docs:
            (d / f"{doc['id']}.md").write_text(
                f"<!-- namespace: {ns} | id: {doc['id']} -->\n"
                f"## metadata\n```json\n{json.dumps(doc['metadata'], indent=2)}\n```\n\n"
                f"## text (embedded densely + BM25-encoded)\n{doc['text']}\n")
        print(f"dumped {len(docs):3d} docs -> {d}")


def main(recreate: bool, dump_dir: Path | None = None) -> None:
    corpora = {NS_RECIPES: recipe_docs() + guide_docs(), NS_EXERCISE_DOCS: exercise_docs()}
    if dump_dir:
        dump(corpora, dump_dir)
        return

    from pinecone_text.sparse import BM25Encoder

    all_texts = [d["text"] for docs in corpora.values() for d in docs]
    enc = BM25Encoder()
    enc.fit(all_texts)
    enc.dump(str(BM25_PATH))
    print(f"BM25 fitted on {len(all_texts)} docs -> {BM25_PATH.name}")

    index = ensure_index(recreate)
    emb = embeddings()
    for ns, docs in corpora.items():
        texts = [d["text"] for d in docs]
        dense = emb.embed_documents(texts)
        sparse = enc.encode_documents(texts)
        vectors = [
            {"id": d["id"], "values": dv, "sparse_values": sv, "metadata": {**d["metadata"], "text": d["text"]}}
            for d, dv, sv in zip(docs, dense, sparse)
        ]
        for i in range(0, len(vectors), 50):
            index.upsert(vectors=vectors[i:i + 50], namespace=ns)
        print(f"Upserted {len(vectors)} vectors into namespace '{ns}'")

    time.sleep(5)
    print("Index stats:", index.describe_index_stats())
    from app.rag import bm25, search
    bm25.cache_clear()
    res = search("high protein vegetarian dinner", flt={"doc_type": {"$eq": "recipe"},
                                                        "allergens": {"$nin": ["tree nuts", "peanuts"]}})
    print("Sample query -> ", [(h["id"], h["metadata"]["title"], h.get("rerank_score")) for h in res["results"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--dump", nargs="?", const=str(DATA_DIR / "rendered_docs"), metavar="DIR",
                    help="write the rendered docs to DIR (default data/rendered_docs) and exit")
    a = ap.parse_args()
    main(a.recreate, Path(a.dump) if a.dump else None)
