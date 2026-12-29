"""Neo4j-backed tools.

Workout planner: FIXED parameterised Cypher (predictable).
Coach:           GraphRAG via LLM-generated Cypher + vector entity lookup (flexible).
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

from langchain_core.tools import tool

from app import db, graph_store as gs
from app.tools.profile import UserId


def _flatten_strings(obj: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, str):
        out.add(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out |= _flatten_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= _flatten_strings(v)
    return out


def _subgraph_for(names: set[str]) -> dict:
    names = {n for n in names if 2 < len(n) < 40}
    if not names:
        return {"nodes": [], "edges": []}
    try:
        return gs.subgraph(sorted(names)[:40])
    except Exception:
        return {"nodes": [], "edges": []}


# ----------------------------------------------------------------- workout planner (fixed Cypher)
@tool(response_format="content_and_artifact")
def safe_exercises(
    user_id: UserId,
    focus: str = "",
    injuries: list[str] | None = None,
    equipment: list[str] | None = None,
    level: str = "",
):
    """Exercises for a muscle (e.g. 'quadriceps', 'glutes', 'chest') or body region ('legs', 'core',
    'back', 'shoulders', 'arms', 'hips') that do NOT aggravate the user's injuries and only need
    available equipment. injuries/equipment default to the user's profile. Empty focus = all."""
    prof = db.get_profile(user_id)
    inj = injuries if injuries is not None else prof["current_injuries"]
    eq = equipment if equipment is not None else (prof["equipment"] or ["bodyweight"])
    lvl = level or prof["fitness_level"]
    ok = gs.safe_exercises(focus, inj, eq, lvl)
    excluded = gs.excluded_exercises(focus, inj) if inj else []
    payload = {"focus": focus or "all", "injuries": inj, "equipment": eq, "level": lvl,
               "safe": ok, "excluded_due_to_injury": excluded}
    sub = _subgraph_for(set(inj) | {r["exercise"] for r in excluded} | ({focus} if focus else set()))
    return json.dumps(payload), {"kind": "cypher", "query": gs.SAFE_EXERCISES.strip(),
                                 "params": {"focus": focus, "injuries": inj, "equipment": eq, "level": lvl},
                                 "rows": len(ok), "subgraph": sub}


@tool(response_format="content_and_artifact")
def exercise_alternatives(user_id: UserId, exercise: str, injuries: list[str] | None = None):
    """Safer alternatives to a specific exercise (filters out ones that aggravate the injuries)."""
    inj = injuries if injuries is not None else db.get_profile(user_id)["current_injuries"]
    rows = gs.alternatives(exercise, inj)
    return json.dumps(rows), {"kind": "cypher", "query": gs.ALTERNATIVES.strip(),
                              "params": {"exercise": exercise, "injuries": inj}, "rows": len(rows),
                              "subgraph": _subgraph_for({exercise, *[r["alternative"] for r in rows]})}


@tool(response_format="content_and_artifact")
def rehab_exercises(injury: str):
    """Exercises commonly used in rehab for an injury (e.g. 'knee pain', 'lower back pain')."""
    rows = gs.rehab(injury)
    return json.dumps(rows), {"kind": "cypher", "query": gs.REHAB.strip(), "params": {"injury": injury},
                              "rows": len(rows), "subgraph": _subgraph_for({injury})}


@tool(response_format="content_and_artifact")
def suitable_class_sessions(user_id: UserId, injuries: list[str] | None = None, days_ahead: int = 7):
    """Which class types are suitable given injuries (graph), and their upcoming sessions (schedule DB).
    Use the session_id with the booking agent to book."""
    inj = injuries if injuries is not None else db.get_profile(user_id)["current_injuries"]
    types = gs.classes_for_injuries(inj)
    start = date.today().isoformat()
    end = (date.today() + timedelta(days=days_ahead)).isoformat()
    for t in types:
        t["upcoming"] = [
            {k: s[k] for k in ("session_id", "starts_at", "name", "level", "spots_left")}
            for s in db.list_sessions(start, end, t["class_type"])
        ][:4] if t["suitable"] else []
    return json.dumps(types), {"kind": "cypher", "query": gs.CLASSES_FOR_INJURIES.strip(),
                               "params": {"injuries": inj}, "rows": len(types),
                               "subgraph": _subgraph_for(set(inj) | {t["class_type"] for t in types})}


# ----------------------------------------------------------------- coach (GraphRAG)
@tool(response_format="content_and_artifact")
def ask_knowledge_graph(question: str):
    """GraphRAG: answer a question about exercises, muscles, injuries, equipment or class types by
    generating Cypher over the Neo4j knowledge graph. Phrase questions with graph terms, e.g.
    'Which exercises aggravate knee pain and what are their alternatives that do not?'"""
    out = gs.graph_qa(question)
    names = _flatten_strings(out["context"])
    content = json.dumps({"answer": out["answer"], "graph_rows": out["context"][:25]})
    return content, {"kind": "graphrag", "cypher": out["cypher"], "rows": len(out["context"]),
                     "subgraph": _subgraph_for(names)}


@tool(response_format="content_and_artifact")
def find_graph_entities(text: str):
    """Vector search over graph node descriptions to map fuzzy user language ('pain behind my kneecap',
    'pulled the back of my thigh') to graph entities like 'knee pain' or 'hamstring strain'."""
    rows = gs.entity_search(text)
    return json.dumps(rows), {"kind": "vector", "query": gs.ENTITY_SEARCH.strip(), "rows": len(rows),
                              "subgraph": _subgraph_for({r["name"] for r in rows[:2]})}


WORKOUT_TOOLS = [safe_exercises, exercise_alternatives, rehab_exercises, suitable_class_sessions]
COACH_TOOLS = [find_graph_entities, ask_knowledge_graph, rehab_exercises]
