"""A small, explicit ReAct agent subgraph (model node <-> ToolNode), shared by all specialists.

Built by hand instead of a prebuilt so every piece is visible in the trace / LangGraph Studio.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Annotated, Callable, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, trim_messages
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.llm import chat_model
from app.state import WellnessState

MAX_HISTORY_MESSAGES = 40


def user_context(state: WellnessState) -> str:
    prof = state.get("user_profile") or {}
    mems = state.get("memories") or []
    mem_lines = "\n".join(f"- {m.get('memory')}" for m in mems) or "- (none retrieved)"
    today = date.today()
    week = ", ".join(f"{d:%a} {d.isoformat()}" for d in (today + timedelta(days=i) for i in range(1, 8)))
    return f"""
## User
user_id: {state.get('user_id')}   today: {today.isoformat()} ({today:%A})
next 7 days: {week}

## HARD constraints (authoritative profile - always respect these)
{json.dumps(prof, indent=1)}

## Long-term memories (Mem0, may be incomplete - use as soft context)
{mem_lines}
"""


def history(messages: list[BaseMessage]) -> list[BaseMessage]:
    return trim_messages(
        messages, max_tokens=MAX_HISTORY_MESSAGES, token_counter=len,
        strategy="last", start_on="human", include_system=False, allow_partial=False,
    )


class AgentOutput(TypedDict):
    # Only these keys flow back to the parent graph (avoids re-appending reducer keys like `trace`).
    messages: Annotated[list[BaseMessage], add_messages]
    active_agent: str


def build_agent(name: str, tools: list[BaseTool], instructions: Callable[[WellnessState], str] | str,
                model=None):
    llm = (model or chat_model()).bind_tools(tools)

    async def agent_model(state: WellnessState):
        text = instructions(state) if callable(instructions) else instructions
        msgs = [SystemMessage(text + "\n" + user_context(state)), *history(state["messages"])]
        resp: AIMessage = await llm.ainvoke(msgs)
        resp.name = name
        return {"messages": [resp], "active_agent": name}

    g = StateGraph(WellnessState, output_schema=AgentOutput)
    g.add_node("agent_model", agent_model)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    g.add_edge(START, "agent_model")
    g.add_conditional_edges("agent_model", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "agent_model")
    return g.compile(name=name)
