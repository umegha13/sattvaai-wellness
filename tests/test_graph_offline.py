"""End-to-end LangGraph flow with scripted fake models (no API keys, no MCP subprocess).

guardrail -> load_memory -> supervisor -> booking agent -> book_session tool -> interrupt()
   approve  -> booking written      reject -> DB unchanged
"""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import app.graph as G
from app import db
from app.agents.base import build_agent
from app.memory import NullMemory
from app.tools.booking_tools import with_confirmation


class _Structured:
    def __init__(self, schema, script):
        self.schema, self.script = schema, script

    async def ainvoke(self, _msgs):
        return self.script[self.schema.__name__].pop(0) if isinstance(self.script[self.schema.__name__], list) \
            else self.script[self.schema.__name__]


class FakeRouter:
    def __init__(self, script):
        self.script = script

    def with_structured_output(self, schema):
        return _Structured(schema, self.script)

    async def ainvoke(self, _msgs):
        return AIMessage("Hi! I can book classes, plan meals and workouts.")


class FakeAgentModel:
    """First call: request a tool call. Afterwards: a final text answer."""

    def __init__(self, tool_call):
        self.tool_call, self.calls = tool_call, 0

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, msgs):
        self.calls += 1
        if self.calls == 1:
            return AIMessage("", tool_calls=[self.tool_call])
        last = msgs[-1].content
        return AIMessage(f"Done: {last}")


def _book_tool():
    def book_session(user_id: str, session_id: int) -> dict:
        """Book a class session."""
        try:
            return {"ok": True, **db.book_session(user_id, session_id)}
        except db.BookingError as e:
            return {"ok": False, "error": str(e)}

    return StructuredTool.from_function(book_session)


async def _noop_agent(state):
    return {"messages": [AIMessage("noop", name="noop")]}


@pytest.fixture
def graph_factory(monkeypatch, seeded):
    monkeypatch.setattr(G, "memory", lambda: NullMemory())

    async def make(session_id: int, routes: list[str]):
        script = {
            "Safety": G.Safety(verdict="ok", reason="booking request"),
            "Route": [G.Route(next=r, reason="test") for r in routes],
            "ConstraintUpdate": G.ConstraintUpdate(),
        }
        monkeypatch.setattr(G, "router_model", lambda: FakeRouter(script))
        tc = {"name": "book_session", "args": {"user_id": "priya", "session_id": session_id},
              "id": "call_1", "type": "tool_call"}
        booking = build_agent("booking", [with_confirmation(_book_tool())], "test", model=FakeAgentModel(tc))
        agents = {"booking": booking, "meal": _noop_agent, "workout": _noop_agent, "coach": _noop_agent}
        return await G.build_graph(InMemorySaver(), agents)

    return make


async def _start(graph, config):
    await graph.ainvoke({"messages": [HumanMessage("Book me into that yoga class")], "user_id": "priya"}, config)
    state = await graph.aget_state(config)
    return state, [i for t in state.tasks for i in t.interrupts]


async def test_booking_requires_approval_and_reject_leaves_db_unchanged(graph_factory, future_session):
    sid = future_session["session_id"]
    graph = await graph_factory(sid, ["booking", "FINISH"])
    config = G.run_config("priya", "t-reject")

    state, pending = await _start(graph, config)
    assert pending, "graph should pause on interrupt before booking"
    assert pending[0].value["action"] == "book_session"
    assert pending[0].value["details"]["session_id"] == sid
    assert db.my_bookings("priya") == []  # nothing written yet

    await graph.ainvoke(Command(resume={"approved": False}), config)
    final = await graph.aget_state(config)
    assert not final.next
    assert db.my_bookings("priya") == []
    trace_types = [e["type"] for e in final.values["trace"]]
    assert trace_types[:3] == ["guardrail", "memory_read", "route"]
    assert "memory_write" in trace_types


async def test_booking_approve_writes_booking(graph_factory, future_session):
    sid = future_session["session_id"]
    graph = await graph_factory(sid, ["booking", "FINISH"])
    config = G.run_config("priya", "t-approve")
    _, pending = await _start(graph, config)
    assert pending
    await graph.ainvoke(Command(resume={"approved": True}), config)
    assert [b["session_id"] for b in db.my_bookings("priya")] == [sid]
    final = await graph.aget_state(config)
    assert final.values["messages"][-1].name == "booking"


async def test_guardrail_red_flag_short_circuits(monkeypatch, seeded):
    monkeypatch.setattr(G, "memory", lambda: NullMemory())
    script = {"Safety": G.Safety(verdict="red_flag", reason="chest pain")}
    monkeypatch.setattr(G, "router_model", lambda: FakeRouter(script))
    graph = await G.build_graph(InMemorySaver(), {k: _noop_agent for k in G.AGENTS})
    config = G.run_config("priya", "t-red")
    out = await graph.ainvoke({"messages": [HumanMessage("crushing chest pain while running")],
                               "user_id": "priya"}, config)
    assert out["messages"][-1].name == "guardrail"
    assert out["messages"][-1].content == G.RED_FLAG_REPLY


def _named_agent(name: str, calls: list[str]):
    async def node(state):
        calls.append(name)
        return {"messages": [AIMessage(f"{name} answer. Want me to do more?", name=name)]}
    return node


async def test_each_agent_answers_once_per_message(monkeypatch, seeded):
    """coach -> workout is a real hand-off; routing back to coach ends the turn instead of repeating."""
    monkeypatch.setattr(G, "memory", lambda: NullMemory())
    script = {"Safety": G.Safety(verdict="ok", reason="t"),
              "Route": [G.Route(next=r, reason="t", user_words=w) for r, w in [
                  ("coach", None), ("workout", "give me a safe leg workout"),
                  ("coach", "knee hurts"), ("workout", "give me a safe leg workout")]],
              "ConstraintUpdate": G.ConstraintUpdate()}
    monkeypatch.setattr(G, "router_model", lambda: FakeRouter(script))
    calls: list[str] = []
    graph = await G.build_graph(InMemorySaver(), {n: _named_agent(n, calls) for n in G.AGENTS})
    config = G.run_config("marcus", "t-once")
    out = await graph.ainvoke({"messages": [HumanMessage("knee hurts, give me a safe leg workout")],
                               "user_id": "marcus"}, config)
    assert calls == ["coach", "workout"]
    assert [e["next"] for e in out["trace"] if e["type"] == "route"] == ["coach", "workout", "FINISH"]


def test_cypher_prompt_only_expects_schema_and_question():
    # Regression: braces in SCHEMA_HINT like {name, level} were read as template variables.
    from app.graph_store import cypher_prompt

    p = cypher_prompt()
    assert set(p.input_variables) == {"schema", "question"}
    text = p.format(schema="(introspected)", question="what aggravates knee pain?")
    assert "(:Exercise {name, level, description})" in text and "knee pain?" in text


async def test_agent_offer_does_not_pull_in_another_agent(monkeypatch, seeded):
    """The coach offering a workout plan is not the user asking for one: the turn ends after the coach."""
    monkeypatch.setattr(G, "memory", lambda: NullMemory())
    script = {"Safety": G.Safety(verdict="ok", reason="t"),
              "Route": [G.Route(next="coach", reason="t"),
                        G.Route(next="workout", reason="user may want a plan", user_words="a safe workout plan")],
              "ConstraintUpdate": G.ConstraintUpdate()}
    monkeypatch.setattr(G, "router_model", lambda: FakeRouter(script))
    calls: list[str] = []
    graph = await G.build_graph(InMemorySaver(), {n: _named_agent(n, calls) for n in G.AGENTS})
    out = await graph.ainvoke({"messages": [HumanMessage("My knee hurts when I squat. What should I avoid?")],
                               "user_id": "marcus"}, G.run_config("marcus", "t-offer"))
    assert calls == ["coach"]
    assert [e["next"] for e in out["trace"] if e["type"] == "route"] == ["coach", "FINISH"]


async def test_unknown_session_is_rejected_without_an_approval_card(graph_factory):
    graph = await graph_factory(99999, ["booking", "FINISH"])
    config = G.run_config("priya", "t-unknown")
    state, pending = await _start(graph, config)
    assert not pending, "no approval card for a session that doesn't exist"
    assert db.my_bookings("priya") == []
