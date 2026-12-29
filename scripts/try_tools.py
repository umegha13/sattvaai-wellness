"""Exercise each agent's technique directly - no chat LLM (OpenRouter/OpenAI) needed.

In the app, the supervisor LLM picks an agent and the agent LLM decides which of these to call.
Here YOU make that call, so you can see exactly what each agent's tools return.

    uv run python -m scripts.try_tools <command> [args]      (run with no command for help)
"""
from __future__ import annotations

import argparse
import asyncio
import json

from app import db
from app.config import NS_EXERCISE_DOCS


def show(title: str, data) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(data, indent=2, default=str) if not isinstance(data, str) else data)


# ---------- Booking agent: MCP (FastMCP server over SQLite, spoken to via the MCP protocol) ----------
async def _mcp(tool: str, **args):
    from app.tools.booking_tools import booking_tools

    tools = {t.name: t for t in await booking_tools(confirm=False)}  # no LangGraph interrupt here
    print(f"[MCP] tools exposed by booking server: {sorted(tools)}")
    print(f"[MCP] calling {tool}({args})")
    out = await tools[tool].ainvoke(args)
    if isinstance(out, list):  # MCP content blocks -> plain JSON rows
        out = [json.loads(b["text"]) if isinstance(b, dict) and b.get("type") == "text" else b for b in out]
    elif isinstance(out, str) and out[:1] in "[{":
        out = json.loads(out)
    return out


def booking(a):
    if a.action == "list":
        args = {k: v for k, v in {"start_date": a.start, "end_date": a.end, "class_type": a.type}.items() if v}
        out = asyncio.run(_mcp("list_classes", **args))
    elif a.action == "book":
        out = asyncio.run(_mcp("book_session", user_id=a.user, session_id=a.id))
    elif a.action == "cancel":
        out = asyncio.run(_mcp("cancel_booking", user_id=a.user, booking_id=a.id))
    else:
        out = asyncio.run(_mcp("my_bookings", user_id=a.user))
    show(f"booking {a.action}", out)


# ---------- Meal planner: RAG (Pinecone hybrid dense+BM25, profile filters, rerank) ----------
def recipes(a):
    from app.rag import nutrition_filter, search

    profile = db.get_profile(a.user)
    flt = nutrition_filter(profile, a.meal_type)
    res = search(a.query, flt=flt, top_k=a.k, mode=a.mode)
    show(f"profile constraints for {a.user}", {"diet": profile["diet"], "food_allergies": profile["food_allergies"]})
    show("Pinecone metadata filter (applied BEFORE similarity)", res["filter"])
    show("candidates before rerank (hybrid score)", res["before_rerank"])
    show("final results", [{"id": h["id"], "title": h["metadata"].get("title"), "kcal": h["metadata"].get("calories"),
                            "allergens": h["metadata"].get("allergens"), "rerank_score": h.get("rerank_score"),
                            "score": h["score"]} for h in res["results"]])


def macros(a):
    from app.nutrition import calc

    items = []
    for spec in a.items:
        food, grams = spec.rsplit(":", 1)
        items.append({"food": food.strip(), "grams": float(grams)})
    show("nutrition_calc (exact macros from foods.csv)", calc(items))


# ---------- Workout planner: fixed, parameterised Cypher tools on Neo4j ----------
def _injuries(a) -> list[str]:
    return a.injury or db.get_profile(a.user)["current_injuries"]


def safe(a):
    from app.graph_store import excluded_exercises, safe_exercises

    p = db.get_profile(a.user)
    inj, eq = _injuries(a), a.equipment or p["equipment"] or ["bodyweight"]
    show("inputs", {"focus": a.focus, "injuries": inj, "equipment": eq})
    show("SAFE exercises", safe_exercises(a.focus, inj, eq))
    show("EXCLUDED (aggravate an injury)", excluded_exercises(a.focus, inj))


def alts(a):
    from app.graph_store import alternatives

    show(f"alternatives to {a.exercise!r} that don't aggravate {_injuries(a)}", alternatives(a.exercise, _injuries(a)))


def rehab(a):
    from app.graph_store import rehab as rehab_q

    show(f"rehab exercises for {a.injury!r}", rehab_q(a.injury))


# ---------- Coach: GraphRAG entry point (Neo4j vector index) + plain-RAG baseline ----------
def entities(a):
    from app.graph_store import entity_search

    show(f"Neo4j vector index 'entity_embedding' -> nearest nodes for {a.text!r}", entity_search(a.text, a.k))


def exdocs(a):
    from app.rag import search

    res = search(a.query, namespace=NS_EXERCISE_DOCS, top_k=a.k)
    show("Pinecone exercise-docs (the plain-RAG baseline)", [
        {"id": h["id"], "rerank_score": h.get("rerank_score"), "text": h["text"][:160]} for h in res["results"]])


# ---------- Memory: Mem0 (local mistral-nemo extraction + embeddinggemma + Pinecone) ----------
def memories(a):
    from app.memory import memory

    m = memory()
    if a.query:
        show(f"Mem0 search for {a.user}: {a.query!r}", [{"memory": x["memory"], "score": round(x.get("score", 0), 3)}
                                                       for x in m.search(a.query, a.user, limit=a.k)])
    else:
        show(f"all Mem0 memories for {a.user}", [x["memory"] for x in m.all(a.user)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("booking", help="Booking agent's MCP tools")
    b.add_argument("action", choices=["list", "book", "cancel", "mine"])
    b.add_argument("--user", default="lena")
    b.add_argument("--id", type=int, help="session_id (book) or booking_id (cancel)")
    b.add_argument("--type", help="class type, e.g. boxing, yoga")
    b.add_argument("--start"), b.add_argument("--end")
    b.set_defaults(fn=booking)

    r = sub.add_parser("recipes", help="Meal planner's Pinecone RAG")
    r.add_argument("query"), r.add_argument("--user", default="priya")
    r.add_argument("--meal-type", choices=["breakfast", "lunch", "dinner", "snack"])
    r.add_argument("--mode", default="hybrid_rerank", choices=["dense", "hybrid", "hybrid_rerank"])
    r.add_argument("-k", type=int, default=5)
    r.set_defaults(fn=recipes)

    m = sub.add_parser("macros", help="Meal planner's nutrition_calc, items as 'food:grams'")
    m.add_argument("items", nargs="+")
    m.set_defaults(fn=macros)

    s = sub.add_parser("safe", help="Workout planner: safe exercises for a muscle/region")
    s.add_argument("focus"), s.add_argument("--user", default="marcus")
    s.add_argument("--injury", action="append"), s.add_argument("--equipment", action="append")
    s.set_defaults(fn=safe)

    al = sub.add_parser("alts", help="Workout planner: safe alternatives to an exercise")
    al.add_argument("exercise"), al.add_argument("--user", default="marcus"), al.add_argument("--injury", action="append")
    al.set_defaults(fn=alts)

    rh = sub.add_parser("rehab", help="Workout planner: rehab exercises for an injury")
    rh.add_argument("injury")
    rh.set_defaults(fn=rehab)

    e = sub.add_parser("entities", help="Coach: Neo4j vector search (GraphRAG entry point)")
    e.add_argument("text"), e.add_argument("-k", type=int, default=5)
    e.set_defaults(fn=entities)

    x = sub.add_parser("exdocs", help="Coach baseline: Pinecone exercise-docs RAG")
    x.add_argument("query"), x.add_argument("-k", type=int, default=3)
    x.set_defaults(fn=exdocs)

    me = sub.add_parser("memories", help="Mem0 long-term memory (all, or search with a query)")
    me.add_argument("query", nargs="?"), me.add_argument("--user", default="lena"), me.add_argument("-k", type=int, default=5)
    me.set_defaults(fn=memories)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
