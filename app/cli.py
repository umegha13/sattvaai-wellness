"""Terminal REPL for the graph (handy before the UI, and for debugging).

    uv run python -m app.cli --user marcus [--thread t1]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from app.graph import open_graph, run_config


async def _drive(graph, payload, config):
    seen: set[str] = set()  # with subgraphs=True a message arrives from the agent and again from its parent
    async for ns, mode, chunk in graph.astream(payload, config, stream_mode=["updates"], subgraphs=True):
        for node, upd in (chunk or {}).items():
            if node == "__interrupt__":
                continue
            if not isinstance(upd, dict):
                continue
            for ev in upd.get("trace", []) or []:
                if ev.get("type") != "__reset__":
                    print(f"  · {json.dumps(ev, default=str)[:220]}")
            for m in upd.get("messages", []) or []:
                if m.id in seen:
                    continue
                seen.add(m.id)
                if isinstance(m, AIMessage) and m.tool_calls:
                    for tc in m.tool_calls:
                        print(f"  → [{m.name}] {tc['name']}({json.dumps(tc['args'])[:160]})")
                elif isinstance(m, ToolMessage):
                    print(f"  ← {m.name}: {str(m.content)[:160]}")
    state = await graph.aget_state(config)
    pending = [i for t in state.tasks for i in t.interrupts]
    return state, pending


async def main(user: str, thread: str):
    config = run_config(user, thread)
    async with open_graph() as graph:
        print(f"user={user} thread={thread}  (ctrl-c to quit)")
        while True:
            q = input("\nyou> ").strip()
            if not q:
                continue
            payload = {"messages": [HumanMessage(q)], "user_id": user}
            while True:
                state, pending = await _drive(graph, payload, config)
                if not pending:
                    break
                req = pending[0].value
                print(f"\n  ⏸  {req['action']} {json.dumps(req['args'])}\n     {json.dumps(req['details'], default=str)}")
                ok = input("  approve? [y/N] ").strip().lower() == "y"
                payload = Command(resume={"approved": ok})
            last = state.values["messages"][-1]
            print(f"\n{last.name or 'assistant'}> {last.content}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="marcus")
    ap.add_argument("--thread", default=None)
    a = ap.parse_args()
    asyncio.run(main(a.user, a.thread or f"{a.user}-{uuid.uuid4().hex[:6]}"))
