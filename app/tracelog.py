"""Shared trace logging for the CLI and the Streamlit app.

Every step of a turn (guardrail, memory, routing, tool calls and results, every LLM call with its
prompt, the reply) is appended to logs/traces.jsonl, one JSON object per line, and a short coloured
summary is printed to the terminal.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import AsyncCallbackHandler

TECHNIQUE = {
    **dict.fromkeys(["list_classes", "get_session", "book_session", "cancel_booking", "my_bookings"],
                    "MCP · FastMCP server over SQLite"),
    "search_recipes": "RAG · Pinecone hybrid search + rerank",
    "ask_knowledge_graph": "GraphRAG · Neo4j, LLM writes the Cypher",
    "find_graph_entities": "GraphRAG · Neo4j vector index lookup",
    **dict.fromkeys(["safe_exercises", "exercise_alternatives", "rehab_exercises", "suitable_class_sessions"],
                    "Cypher tool · Neo4j, fixed query"),
    **dict.fromkeys(["get_profile", "update_profile", "log_meal", "log_workout", "log_metric", "get_progress"],
                    "plain tool · SQLite"),
    **dict.fromkeys(["find_foods", "nutrition_calc"], "plain tool · food table (code math)"),
    "submit_meal_plan": "plain tool · code validator",
}
LOG = Path(__file__).resolve().parents[1] / "logs" / "traces.jsonl"
C = {"dim": "\033[2m", "b": "\033[1m", "g": "\033[32m", "y": "\033[33m", "c": "\033[36m", "m": "\033[35m",
     "r": "\033[31m", "0": "\033[0m"}


def say(color: str, text: str) -> None:
    print(f"{C[color]}{text}{C['0']}", flush=True)


class LLMCalls(AsyncCallbackHandler):
    """Prints one line per LLM call: which graph node made it, which model, how long it took."""

    def __init__(self, log, show_prompts: bool = False):
        self.show_prompts = show_prompts
        self.start: dict = {}
        self.log = log
        self.count = 0

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kw):
        node = (metadata or {}).get("langgraph_node", "?")
        self.start[run_id] = (time.time(), node,
                              (metadata or {}).get("ls_model_name") or kw.get("invocation_params", {}).get("model"))
        params = kw.get("invocation_params") or {}
        tools = [t.get("function", t).get("name") if isinstance(t, dict) else getattr(t, "name", str(t))
                 for t in params.get("tools") or []]
        rf = params.get("response_format") or params.get("ls_structured_output_format") or None
        if isinstance(rf, dict):
            schema = (rf.get("json_schema") or rf.get("schema") or {}).get("name") or rf.get("type")
        else:
            schema = getattr(rf, "__name__", None) if rf else None
        if not schema and (metadata or {}).get("ls_structured_output_format"):
            schema = str((metadata or {})["ls_structured_output_format"].get("schema", {}).get("title", "JSON"))
        msgs = [{"role": m.type, "content": m.content,
                 **({"tool_calls": m.tool_calls} if getattr(m, "tool_calls", None) else {})} for m in messages[0]]
        self.log({"type": "llm_prompt", "node": node, "messages": msgs, "tools_offered": tools,
                  "structured_output": schema})
        if self.show_prompts:
            say("b", f"\n   ┌── PROMPT → [{node}]" + (f" · tools offered: {', '.join(tools)}" if tools else "")
                + (f" · must answer as JSON: {schema}" if schema else ""))
            for m in msgs:
                body = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"], default=str)
                if m.get("tool_calls"):
                    body += "\n(tool calls: " + json.dumps(m["tool_calls"], default=str)[:600] + ")"
                print(f"   │ {C['c']}{m['role'].upper()}{C['0']}: " + body.replace("\n", "\n   │   "))
            say("b", "   └──")

    async def on_llm_end(self, response, *, run_id, **kw):
        t0, node, model = self.start.pop(run_id, (time.time(), "?", "?"))
        self.count += 1
        usage = {}
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
        except (AttributeError, IndexError):
            pass
        toks = f", {usage.get('input_tokens', '?')}→{usage.get('output_tokens', '?')} tokens" if usage else ""
        say("dim", f"      🤖 LLM call #{self.count} in [{node}] · {model} · {time.time() - t0:.1f}s{toks}")
        self.log({"type": "llm_call", "node": node, "model": model, "seconds": round(time.time() - t0, 2),
                  **{k: usage.get(k) for k in ("input_tokens", "output_tokens")}})


def show(ev: dict, agent: str) -> None:
    t = ev.get("type")
    if t == "guardrail":
        say("g" if ev["verdict"] == "ok" else "r", f"🛡️  Guardrail: {ev['verdict']}. {ev.get('reason', '')}")
    elif t == "memory_read":
        hits = ev.get("hits", [])
        say("m", f"🧠 Memory read: {len(hits)} Mem0 memories" + ("" if ev.get("enabled") else " (Mem0 off)")
            + " + profile from SQLite")
        for h in hits[:5]:
            say("dim", f"      - {h['memory']}")
    elif t == "route":
        say("c", f"🔀 Supervisor (hop {ev['hop']}) → {C['b']}{ev['next']}{C['0']}{C['c']}. {ev.get('reason', '')}")
    elif t == "tool_call":
        say("y", f"   🔧 {agent} agent calls {C['b']}{ev['name']}{C['0']}{C['y']}  [{TECHNIQUE.get(ev['name'], 'tool')}]")
        say("dim", "      args: " + json.dumps(ev["args"], default=str)[:300])
    elif t == "tool_result":
        art = ev.get("artifact") or {}
        if art.get("kind") == "rag":
            say("dim", f"      📚 Pinecone {art.get('mode')} · filter {json.dumps(art.get('filter'))}")
            cands = art.get("before_rerank") or []
            say("dim", f"      hybrid search: {len(cands)} candidates · "
                + ", ".join(f"{h['id']} {h.get('score', 0):.2f}" for h in cands[:8]) + (" …" if len(cands) > 8 else ""))
            say("dim", "      after rerank (sent to LLM): " + ", ".join(
                f"{h['id']} {h['metadata'].get('title')} ({h.get('rerank_score') or 0:.2f})" for h in art.get("results", [])))
        elif art.get("kind") == "meal_plan":
            rep = art.get("report") or {}
            say("dim", f"      📋 plan check: {'ok' if rep.get('ok') else str(len(rep.get('errors', []))) + ' problem(s)'}"
                + "".join(f"\n         - {e}" for e in (rep.get("errors") or [])[:6]))
        else:
            say("dim", f"      ↩️  {ev['name']} returned: " + str(ev["content"]).replace("\n", " ")[:300])
    elif t == "parallel_part":
        say("c", f"⚡ Parallel part finished: {ev['agent']}")
    elif t == "merge":
        say("c", f"🧩 Merged parts: {', '.join(ev['parts'])}")
    elif t == "memory_write":
        w = ev.get("written", [])
        say("m", f"💾 Memory write: {len(w)} change(s)")
        for m in w[:5]:
            say("dim", f"      - {m.get('event')}: {m.get('memory')}")
    elif t == "constraint_promoted":
        say("g", f"🔒 Saved to profile: {json.dumps(ev['changes'])}")
    elif t == "error":
        say("r", f"❌ {ev.get('message')}")


class TraceLog:
    """Appends one turn's events to logs/traces.jsonl, tagged with time, run id, user and thread."""

    def __init__(self, user: str, thread: str, source: str):
        self.base = {"run": uuid.uuid4().hex[:8], "user": user, "thread": thread, "source": source}
        LOG.parent.mkdir(exist_ok=True)

    @property
    def run_id(self) -> str:
        return self.base["run"]

    def __call__(self, ev: dict) -> None:
        with LOG.open("a") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"), **self.base, **ev},
                               default=str) + "\n")
