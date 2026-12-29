"""Pinecone retrieval: hybrid (dense + BM25 sparse) search with metadata filters and hosted reranking.

Index layout (single serverless index, metric=dotproduct so sparse+dense scores add up):
  namespace "nutrition"      -> recipes + nutrition guides
  namespace "exercise-docs"  -> plain-text rendering of the exercise graph (RAG baseline for evals)
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.config import DATA_DIR, NS_RECIPES, settings
from app.llm import embeddings, require
from app.nutrition import normalise_allergies

BM25_PATH = DATA_DIR / "bm25_params.json"


@lru_cache
def pinecone_client():
    require(settings.has_pinecone, "PINECONE_API_KEY")
    from pinecone import Pinecone

    return Pinecone(api_key=settings.pinecone_api_key)


@lru_cache
def knowledge_index():
    return pinecone_client().Index(settings.pinecone_index)


@lru_cache
def bm25():
    """BM25 encoder fitted on our corpus at ingest time (None if not available -> dense only)."""
    try:
        from pinecone_text.sparse import BM25Encoder
    except Exception:  # pragma: no cover
        return None
    if not BM25_PATH.exists():
        return None
    return BM25Encoder().load(str(BM25_PATH))


def hybrid_scale(dense: list[float], sparse: dict[str, list], alpha: float):
    """Convex combination: alpha weights dense, (1-alpha) weights sparse."""
    return [v * alpha for v in dense], {
        "indices": sparse["indices"],
        "values": [v * (1 - alpha) for v in sparse["values"]],
    }


def nutrition_filter(profile: dict[str, Any] | None, meal_type: str | None = None) -> dict[str, Any]:
    """Metadata filter that enforces HARD constraints at retrieval time."""
    f: dict[str, Any] = {}
    if profile:
        allergens = sorted(normalise_allergies(profile.get("food_allergies", [])))
        if allergens:
            f["allergens"] = {"$nin": allergens}
        diet = (profile.get("diet") or "omnivore").lower()
        if diet in ("vegan", "vegetarian", "pescatarian"):
            f["diet"] = {"$in": {"vegan": ["vegan"], "vegetarian": ["vegan", "vegetarian"],
                                 "pescatarian": ["vegan", "vegetarian", "pescatarian"]}[diet]}
    if meal_type:
        f["meal_type"] = {"$eq": meal_type}
    return f


def search(
    query: str,
    namespace: str = NS_RECIPES,
    top_k: int = 5,
    flt: dict[str, Any] | None = None,
    mode: str = "hybrid_rerank",  # dense | hybrid | hybrid_rerank
    alpha: float | None = None,
) -> dict[str, Any]:
    """Return {"results": [...], "before_rerank": [...], "mode": ..., "filter": ...}."""
    alpha = settings.hybrid_alpha if alpha is None else alpha
    dense = embeddings().embed_query(query)
    kwargs: dict[str, Any] = {"namespace": namespace, "include_metadata": True,
                              "top_k": top_k * 3 if mode == "hybrid_rerank" else top_k}
    if flt:
        kwargs["filter"] = flt
    enc = bm25() if mode != "dense" else None
    if enc is not None:
        d, s = hybrid_scale(dense, enc.encode_queries(query), alpha)
        kwargs.update(vector=d, sparse_vector=s)
    else:
        kwargs["vector"] = dense
    res = knowledge_index().query(**kwargs)
    hits = [
        {"id": m.id, "score": round(float(m.score), 4), "text": (m.metadata or {}).get("text", ""),
         "metadata": {k: v for k, v in (m.metadata or {}).items() if k != "text"}}
        for m in res.matches
    ]
    before = [{"id": h["id"], "score": h["score"], "title": h["metadata"].get("title")} for h in hits]
    if mode == "hybrid_rerank" and hits:
        rr = pinecone_client().inference.rerank(
            model=settings.rerank_model,
            query=query,
            documents=[{"id": h["id"], "text": h["text"]} for h in hits],
            rank_fields=["text"],
            top_n=top_k,
            return_documents=False,
        )
        hits = [{**hits[r.index], "rerank_score": round(float(r.score), 4)} for r in rr.data]
    return {"results": hits[:top_k], "before_rerank": before, "mode": mode if enc else "dense",
            "filter": flt or {}}
