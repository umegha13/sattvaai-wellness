"""Ask Sattva one question from the terminal and watch every step live.

    uv run python -m scripts.ask "Show me yoga classes this week"
    uv run python -m scripts.ask --user marcus "My knee hurts when I squat"
    uv run python -m scripts.ask --new "..."       # start a fresh conversation thread
    uv run python -m scripts.ask --prompts "..."   # also print the exact prompt sent on every LLM call

Prints, in order: guardrail, memory, supervisor routing, each agent's tool calls labelled with the
technique behind them (MCP / RAG / GraphRAG / Cypher tool / plain tool), every LLM call with timing,
and the final reply. Every event is also appended to logs/traces.jsonl (one JSON object per line).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from app.tracelog import C, LOG, TECHNIQUE, LLMCalls, TraceLog, say, show

STATE = Path("logs/.ask_thread")


def _quiet() -> None:
    import logging
    import os
    import warnings

    os.environ.setdefault("POSTHOG_DISABLED", "1")
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    warnings.filterwarnings("ignore")
    for name in ("mcp", "mcp.server", "mcp.server.lowlevel.server", "mem0", "posthog", "httpx"):
        logging.getLogger(name).setLevel(logging.ERROR)


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--user", default="priya", help="user id, e.g. priya, marcus, lena")
    p.add_argument("--new", action="store_true", help="start a new conversation thread")
    p.add_argument("--prompts", action="store_true", help="print the full prompt sent on every LLM call")
    a = p.parse_args()
    _quiet()

    from app.graph import open_graph, run_config

    key = f"{a.user}"
    threads = json.loads(STATE.read_text()) if STATE.exists() else {}
    if a.new or key not in threads:
        threads[key] = f"cli-{a.user}-{uuid.uuid4().hex[:6]}"
        STATE.write_text(json.dumps(threads))
    thread = threads[key]
    log = TraceLog(a.user, thread, source="cli")

    calls = LLMCalls(log, a.prompts)
    cfg = run_config(a.user, thread) | {"callbacks": [calls]}
    say("b", f"\n👤 {a.user}: {a.question}")
    say("dim", f"   thread {thread} · run {log.run_id}\n")
    log({"type": "question", "text": a.question})
    t0 = time.time()
    payload = {"messages": [HumanMessage(a.question)], "user_id": a.user}

    seen: set = set()  # tool-call ids already shown (sub-graphs re-send their messages)
    async with open_graph() as g:
        while True:
            interrupted = None
            async for ns, upd in g.astream(payload, cfg, stream_mode="updates", subgraphs=True):
                agent = next((str(n).split(":")[0] for n in ns), "")
                for node, u in (upd or {}).items():
                    if node == "__interrupt__":
                        interrupted = u[0].value
                        continue
                    if not isinstance(u, dict):
                        continue
                    for ev in u.get("trace", []) or []:
                        if ev.get("type") != "__reset__":
                            show(ev, agent), log(ev)
                    for m in u.get("messages", []) or [] if ns else []:  # agent-level messages only
                        if isinstance(m, AIMessage) and m.tool_calls:
                            for tc in m.tool_calls:
                                if ("call", tc.get("id")) in seen:
                                    continue
                                seen.add(("call", tc.get("id")))
                                ev = {"type": "tool_call", "agent": agent, "name": tc["name"], "args": tc["args"]}
                                show(ev, agent), log(ev | {"technique": TECHNIQUE.get(tc["name"])})
                        elif isinstance(m, ToolMessage):
                            if ("result", m.tool_call_id) in seen:
                                continue
                            seen.add(("result", m.tool_call_id))
                            ev = {"type": "tool_result", "name": m.name, "content": m.content,
                                  "artifact": m.artifact if isinstance(m.artifact, dict) else None}
                            show(ev, agent), log(ev)
            if not interrupted:
                break
            say("y", f"\n⏸️  Approval needed: {json.dumps(interrupted, default=str)[:300]}")
            ok = input("   Approve? [y/N] ").strip().lower() == "y"
            log({"type": "approval", "approved": ok})
            payload = Command(resume={"approved": ok})

        state = await g.aget_state(cfg)
    reply = next((m.content for m in reversed(state.values["messages"])
                  if isinstance(m, AIMessage) and m.content and not m.tool_calls), "<no reply>")
    say("b", f"\n🌿 Sattva: {C['0']}{reply}")
    secs = time.time() - t0
    say("dim", f"\n⏱  {secs:.0f}s total · {calls.count} LLM calls · logged to {LOG}")
    log({"type": "reply", "text": reply, "seconds": round(secs, 1), "llm_calls": calls.count})


if __name__ == "__main__":
    asyncio.run(main())
