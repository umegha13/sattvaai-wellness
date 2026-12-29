"""Live checks against real services. Run with:  uv run pytest -m live
Needs .env filled in and the ingest/seed scripts run."""
import pytest

from app.config import NS_EXERCISE_DOCS, NS_RECIPES, settings

pytestmark = pytest.mark.live


@pytest.mark.skipif(not (settings.has_llm and settings.has_pinecone), reason="needs an LLM key + Pinecone")
def test_pinecone_hybrid_rerank_respects_allergen_filter():
    from app.rag import search

    res = search("peanut butter banana toast", namespace=NS_RECIPES, top_k=5,
                 flt={"allergens": {"$nin": ["peanuts", "tree nuts"]}, "doc_type": {"$eq": "recipe"}})
    assert res["results"]
    assert all("peanuts" not in h["metadata"]["allergens"] for h in res["results"])
    assert res["mode"] == "hybrid_rerank" and "rerank_score" in res["results"][0]
    ex = search("knee friendly quad exercise", namespace=NS_EXERCISE_DOCS, top_k=3)
    assert ex["results"]


@pytest.mark.skipif(not settings.has_neo4j, reason="needs Neo4j")
def test_neo4j_knee_pain_excludes_squats_and_offers_alternatives():
    from app import graph_store as gs

    safe = {r["exercise"] for r in gs.safe_exercises("quadriceps", ["knee pain"], ["bodyweight", "dumbbells",
                                                                                   "barbell", "box", "bench",
                                                                                   "machine"], "advanced")}
    assert "back squat" not in safe and "bulgarian split squat" not in safe
    assert safe & {"box squat", "spanish squat", "wall sit"}
    alts = {r["alternative"] for r in gs.alternatives("back squat", ["knee pain"])}
    assert "box squat" in alts


@pytest.mark.skipif(not (settings.has_neo4j and settings.has_llm), reason="needs Neo4j + OpenAI")
def test_graphrag_generates_cypher():
    from app import graph_store as gs

    out = gs.graph_qa("Which exercises aggravate knee pain?")
    assert "MATCH" in out["cypher"].upper()
    assert "squat" in out["answer"].lower()


@pytest.mark.skipif(not settings.has_llm, reason="needs an LLM key")
def test_supervisor_routing_sample():
    from langchain_core.messages import HumanMessage, SystemMessage

    from app.graph import SUPERVISOR_PROMPT, Route
    from app.llm import router_model
    from evals.datasets import ROUTING

    router = router_model().with_structured_output(Route)
    sample = ROUTING[::3][:10]
    correct = sum(router.invoke([SystemMessage(SUPERVISOR_PROMPT),
                                 HumanMessage(f"Conversation for this turn:\nUSER: {p}\n\nWho should act next?")]
                                ).next == lbl for p, lbl in sample)
    assert correct >= 8


def _ollama_up() -> bool:
    import urllib.request

    try:
        urllib.request.urlopen(f"{settings.ollama_host}/api/tags", timeout=2)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _ollama_up(), reason="needs Ollama running locally")
def test_embeddinggemma_dims_and_normalisation():
    import math

    from app.llm import embeddings

    doc = embeddings().embed_documents(["Lentil and sweet potato curry"])[0]
    q = embeddings().embed_query("plant-based dinner")
    assert len(doc) == len(q) == settings.embedding_dims
    assert math.isclose(math.sqrt(sum(x * x for x in q)), 1.0, abs_tol=1e-3)  # dotproduct == cosine


@pytest.mark.parametrize("text, expected", [
    ("What rehab exercises help knee pain?", None),
    ("Which foods contain tree nuts?", None),
    ("My knee hurts when I run", {"current_injuries": ["knee pain"]}),
    ("I really hate evening workouts, mornings suit me much better", None),  # not a food dislike
    ("I sprained my ankle yesterday", {"current_injuries": ["ankle sprain"]}),
])
async def test_questions_about_a_condition_do_not_change_the_profile(monkeypatch, text, expected):
    from app import graph, llm

    llm.router_model.cache_clear()  # its HTTP client is tied to the previous test's event loop
    writes = []
    monkeypatch.setattr(graph.db, "update_profile", lambda uid, ch: writes.append(ch))
    changes = await graph.promote_constraints("lena", text)
    if expected is None:
        assert changes is None and not writes
    else:
        assert changes and changes.get("current_injuries") == expected["current_injuries"]
