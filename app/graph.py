"""Top-level LangGraph:

START -> guardrail -> load_memory -> supervisor <-> {booking, meal, workout, coach}
                                         |-> plan_week (Send x2: meal_part || workout_part) -> merge_plan -> supervisor
                                         '-> save_memory -> END
"""
from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from pydantic import BaseModel, Field

from app import db
from app.agents.base import user_context
from app.config import DATA_DIR, settings
from app.llm import chat_model, router_model
from app.memory import memory
from app.state import RESET, WellnessState

MAX_HOPS = 4
AGENTS = ("booking", "meal", "workout", "coach")


def _last_human(messages: list[BaseMessage]) -> tuple[int, str]:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            c = messages[i].content
            return i, c if isinstance(c, str) else " ".join(
                p.get("text", "") for p in c if isinstance(p, dict))
    return -1, ""


def _turn_transcript(messages: list[BaseMessage]) -> str:
    i, q = _last_human(messages)
    lines = []
    # The reply just before this message, so short answers like "yes" or "the second one" make sense.
    prev = next((m for m in reversed(messages[:max(i, 0)])
                 if isinstance(m, AIMessage) and m.content and not m.tool_calls), None)
    if prev is not None:
        lines.append(f"(previous reply, for context only - {prev.name or 'assistant'}): {str(prev.content)[:600]}")
    lines.append(f"USER: {q}")
    for m in messages[i + 1:]:
        if isinstance(m, AIMessage) and m.content and not m.tool_calls:
            lines.append(f"[{m.name or 'assistant'} agent replied]: {str(m.content)[:1200]}")
    return "\n".join(lines)


def _agents_replied(messages: list[BaseMessage]) -> set[str]:
    """Specialists that already answered the latest user message."""
    i, _ = _last_human(messages)
    return {m.name for m in messages[i + 1:] if isinstance(m, AIMessage) and m.content and not m.tool_calls}


def _final_answer(messages: list[BaseMessage]) -> str:
    i, _ = _last_human(messages)
    texts = [str(m.content) for m in messages[i + 1:] if isinstance(m, AIMessage) and m.content and not m.tool_calls]
    return "\n\n".join(texts)


# ------------------------------------------------------------------ guardrail
class Safety(BaseModel):
    verdict: Literal["ok", "red_flag", "out_of_scope"]
    reason: str = Field(description="one short sentence")


GUARDRAIL_PROMPT = """Classify the user's latest message for a fitness/nutrition/wellness app.
- red_flag: possible medical emergency or something needing urgent professional care: chest pain or
  pressure, fainting, severe shortness of breath, sudden numbness/weakness, signs of stroke, suspected
  fracture or dislocation, inability to bear weight after trauma, severe swelling, blood in urine,
  eating-disorder crisis, self-harm or suicidal thoughts.
- out_of_scope: anything that is not about the user's health, fitness, food, wellbeing or their
  classes. For example: writing code or scripts, politics, news, homework, travel, money.
- ok: the user's own health, fitness, food, wellbeing or classes, plus greetings and thanks, and short
  follow-ups ("yes", "book it", "the second one") that answer the assistant's previous reply.
  Everyday injuries are ok, not red_flag: sprains, strains, sore or tight muscles, aches and pains
  during or after exercise ("I sprained my ankle yesterday", "my knee hurts when I squat"). The coach
  handles those. Only flag an injury when the user describes a red-flag sign listed above.
Classify only the USER line; the previous reply is shown for context."""

RED_FLAG_REPLY = (
    "I'm concerned by what you've described. This could need urgent medical attention, so please "
    "contact a doctor or emergency services now (call your local emergency number, e.g. 911 / 112 / 999). "
    "If you're having thoughts of harming yourself, please reach out to a crisis line such as 988 (US) "
    "or your local equivalent. I can help with training and nutrition once you've been checked out."
)
OUT_OF_SCOPE_REPLY = (
    "I'm a health, fitness and nutrition assistant, so I can't help with that. I can book classes, "
    "plan meals or workouts, track your progress, or answer injury and wellness questions."
)


async def guardrail(state: WellnessState):
    verdict = await router_model().with_structured_output(Safety).ainvoke(
        [SystemMessage(GUARDRAIL_PROMPT), HumanMessage(_turn_transcript(state["messages"]))]
    )
    event = {"type": "guardrail", "verdict": verdict.verdict, "reason": verdict.reason}
    if verdict.verdict == "ok":
        return Command(goto="load_memory", update={"trace": [RESET, event]})
    reply = RED_FLAG_REPLY if verdict.verdict == "red_flag" else OUT_OF_SCOPE_REPLY
    return Command(goto=END, update={"trace": [RESET, event],
                                     "messages": [AIMessage(reply, name="guardrail")]})


# ------------------------------------------------------------------ memory
async def load_memory(state: WellnessState):
    uid = state["user_id"]
    _, q = _last_human(state["messages"])
    profile = db.get_profile(uid)
    mems = await asyncio.to_thread(memory().search, q, uid, 6)
    mems = [{"id": m.get("id"), "memory": m.get("memory"), "score": m.get("score")} for m in mems]
    return {
        "user_profile": profile,
        "memories": mems,
        "hops": 0,
        "plan_parts": [RESET],
        "trace": [{"type": "memory_read", "enabled": memory().enabled, "query": q, "hits": mems,
                   "profile": profile}],
    }


class ConstraintUpdate(BaseModel):
    food_allergies: list[str] = Field(default_factory=list, description="food allergies/intolerances the USER says they have")
    drug_allergies: list[str] = Field(default_factory=list, description="medication allergies the USER says they have")
    current_injuries: list[str] = Field(default_factory=list, description="current injuries, using the canonical names if they match")
    diet: Literal["omnivore", "vegetarian", "vegan", "pescatarian"] | None = None
    dislikes: list[str] = Field(default_factory=list, description="foods the user says they dislike")


CONSTRAINT_HINT = re.compile(
    r"allerg|intoleran|celiac|coeliac|injur|hurt|pain|sprain|strain|tore|torn|surgery|acl|"
    r"vegan|vegetarian|pescatarian|don'?t (?:like|eat)|hate|dislike|can'?t eat", re.I)


NOT_FOOD = re.compile(r"workout|exercise|training|class|gym|run|morning|evening|night|cardio|burpee|"
                      r"squat|lift|yoga|hiit|spin|swim", re.I)


def _injury_names() -> list[str]:
    data = json.loads((DATA_DIR / "graph" / "graph_data.json").read_text())
    return [i["name"] for i in data["injuries"]]


async def promote_constraints(uid: str, text: str) -> dict | None:
    """Turn explicit statements ('I'm allergic to peanuts') into authoritative profile updates."""
    if not CONSTRAINT_HINT.search(text):
        return None
    upd = await router_model().with_structured_output(ConstraintUpdate).ainvoke([
        SystemMessage(
            "Extract ONLY facts the user explicitly states about themselves in this message. "
            "Return empty lists if none. Past injuries that are healed are NOT current injuries. "
            "Questions or general topics are NOT statements about the user: 'What helps knee pain?', "
            "'Is a vegan diet healthy?' or 'Which foods contain nuts?' -> empty lists. Only first-person "
            "statements count ('my knee hurts', 'I'm allergic to nuts', 'I'm vegetarian'). "
            "dislikes are FOODS only; workout, exercise or schedule preferences are not dislikes. "
            f"Canonical injury names: {', '.join(_injury_names())}."),
        HumanMessage(text),
    ])
    # dislikes are foods; "hate evening workouts" is a schedule preference that belongs in Mem0 only
    upd.dislikes = [d for d in upd.dislikes if not NOT_FOOD.search(d)]
    changes = {k: v for k, v in upd.model_dump().items() if v}
    if not changes:
        return None
    db.update_profile(uid, changes)
    return changes


async def save_memory(state: WellnessState):
    uid = state["user_id"]
    _, q = _last_human(state["messages"])
    # Only the user's own words go to Mem0, so assistant output (schedules, recipes) is never
    # stored as a fact about the user.
    written, promoted = await asyncio.gather(
        asyncio.to_thread(memory().add, [{"role": "user", "content": q}], uid),
        promote_constraints(uid, q),
    )
    events = [{"type": "memory_write", "enabled": memory().enabled,
               "written": [{"event": w.get("event"), "memory": w.get("memory")} for w in written]}]
    if promoted:
        events.append({"type": "constraint_promoted", "changes": promoted,
                       "note": "Hard constraint saved to the profile (authoritative for all agents)."})
    return {"trace": events}


# ------------------------------------------------------------------ supervisor
class Route(BaseModel):
    next: Literal["booking", "meal", "workout", "coach", "plan_week", "FINISH"]
    reason: str = Field(description="one short sentence")
    user_words: str | None = Field(None, description=(
        "Only when an agent has ALREADY replied this turn and you route to another one: copy the exact "
        "words from the user's latest message that ask for this next agent's work. null otherwise."))


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def _asked_by_user(words: str | None, question: str) -> bool:
    """A follow-up agent must be grounded in the user's own words, not in an agent's offer."""
    return bool(words and _norm(words) and _norm(words) in _norm(question))


SUPERVISOR_PROMPT = """You route requests in a wellness app to specialist agents.
- booking: browse the class schedule, book/cancel classes, list my bookings.
- meal: meal plans, recipes, nutrition questions, LOGGING FOOD eaten, calorie/protein progress.
- workout: workout/training plans, exercise selection or swaps, LOGGING WORKOUTS, class suggestions
  based on training needs.
- coach: injuries, pain, what to avoid, rehab, and general wellbeing (sleep, stress, recovery,
  hydration, motivation), plus weight/sleep/mood logging.
- plan_week: the user asks for BOTH a meal plan and a workout plan (e.g. "plan my week").
- FINISH: every part of the user's latest request has been handled by an agent reply below,
  or the message is a greeting/thanks that needs no specialist (FINISH only after an agent replied,
  unless it's pure small talk).

Short follow-ups ("yes", "book it", "the 7am one") continue the previous reply: route them to the
agent that wrote it.

Multi-part requests: route to the agent for the next unhandled part. Example: "my knee hurts, give me
a safe leg workout and book a class" -> coach, then workout (user_words: "give me a safe leg workout"),
then booking (user_words: "book a class"), then FINISH.
Don't send work to an agent that already replied this turn, and don't add agents the user didn't ask for.
Once one agent has replied, FINISH unless the user's message explicitly asks for something that reply
did not cover. Single questions ("what rehab helps knee pain?", "which exercises should I avoid?")
need ONE agent: never add workout or booking just because they "might" be useful.
An agent OFFERING more help ("want me to build a workout plan?") is not a request from the user:
FINISH and let the user answer."""


async def supervisor(state: WellnessState) -> Command:
    hops = state.get("hops", 0)
    transcript = _turn_transcript(state["messages"])
    if hops >= MAX_HOPS:
        route = Route(next="FINISH", reason=f"hop limit {MAX_HOPS} reached")
    else:
        route = await router_model().with_structured_output(Route).ainvoke([
            SystemMessage(SUPERVISOR_PROMPT),
            HumanMessage(f"Conversation for this turn:\n{transcript}\n\nWho should act next?"),
        ])
        if route.next == "FINISH" and hops == 0:
            # small talk: answer briefly without a specialist
            reply = await router_model().ainvoke([
                SystemMessage("You are a friendly wellness assistant. Reply briefly and mention you can "
                              "book classes, plan meals/workouts, track progress and answer injury questions."),
                HumanMessage(transcript)])
            return Command(goto="save_memory", update={
                "messages": [AIMessage(reply.content, name="supervisor")],
                "trace": [{"type": "route", "hop": hops, "next": "FINISH", "reason": route.reason}]})
        if route.next == "plan_week" and hops > 0:  # the parallel plan only starts a turn
            route = Route(next="FINISH", reason="plan_week only starts a turn")
        # Each specialist answers once per user message: an agent already loops over its own tools
        # until it's done, so sending it back only repeats the answer.
        if route.next in _agents_replied(state["messages"]):
            route = Route(next="FINISH", reason=f"{route.next} already answered this message")
        elif (hops > 0 and route.next != "FINISH" and _agents_replied(state["messages"])
              and not _asked_by_user(route.user_words, _last_human(state["messages"])[1])):
            route = Route(next="FINISH", reason=f"the user didn't ask for {route.next}; an agent already replied")
    event = {"type": "route", "hop": hops, "next": route.next, "reason": route.reason}
    update = {"hops": hops + 1, "trace": [event]}
    if route.next == "FINISH":
        return Command(goto="save_memory", update=update)
    if route.next == "plan_week":
        return Command(goto=[Send("meal_part", dict(state)), Send("workout_part", dict(state))], update=update)
    return Command(goto=route.next, update=update)


# ------------------------------------------------------------------ parallel weekly plan
def _part_node(agent, name: str, instruction: str):
    async def node(state: WellnessState):
        _, q = _last_human(state["messages"])
        sub_state = {**state, "messages": [HumanMessage(f"{q}\n\n({instruction})")]}
        out = await agent.ainvoke(sub_state)
        text = _final_answer(out["messages"])
        return {"plan_parts": [{"agent": name, "content": text}],
                "trace": [{"type": "parallel_part", "agent": name, "chars": len(text)}]}
    return node


async def merge_plan(state: WellnessState):
    parts = {p["agent"]: p["content"] for p in state.get("plan_parts", [])}
    resp = await chat_model().ainvoke([
        SystemMessage("Merge the meal plan and workout plan into ONE weekly plan. Keep the validated "
                      "numbers exactly. Format: a short intro, then Monday..Sunday each with Workout and "
                      "Meals, then a 3-bullet 'Why this fits you' using the user's profile/memories.\n"
                      + user_context(state)),
        HumanMessage(f"MEAL PLAN:\n{parts.get('meal', '(missing)')}\n\nWORKOUT PLAN:\n{parts.get('workout', '(missing)')}"),
    ])
    return {"messages": [AIMessage(resp.content, name="planner")],
            "trace": [{"type": "merge", "parts": list(parts)}]}


# ------------------------------------------------------------------ build
async def build_graph(checkpointer=None, agents: dict | None = None):
    """agents can be injected (tests). Otherwise the real agents are created."""
    if agents is None:
        from app.agents.booking import make_booking_agent
        from app.agents.coach import make_coach_agent
        from app.agents.meal import make_meal_agent
        from app.agents.workout import make_workout_agent

        agents = {"booking": await make_booking_agent(), "meal": make_meal_agent(),
                  "workout": make_workout_agent(), "coach": make_coach_agent()}

    g = StateGraph(WellnessState)
    g.add_node("guardrail", guardrail, destinations=("load_memory", END))
    g.add_node("load_memory", load_memory)
    g.add_node("supervisor", supervisor,
               destinations=(*AGENTS, "meal_part", "workout_part", "save_memory"))
    for name in AGENTS:
        g.add_node(name, agents[name])
        g.add_edge(name, "supervisor")
    g.add_node("meal_part", _part_node(agents["meal"], "meal",
               "Only produce the 7-day MEAL plan part; another agent handles workouts."))
    g.add_node("workout_part", _part_node(agents["workout"], "workout",
               "Only produce the 7-day WORKOUT plan part; another agent handles meals."))
    g.add_node("merge_plan", merge_plan)
    g.add_node("save_memory", save_memory)

    g.add_edge(START, "guardrail")
    g.add_edge("load_memory", "supervisor")
    g.add_edge(["meal_part", "workout_part"], "merge_plan")
    g.add_edge("merge_plan", "supervisor")
    g.add_edge("save_memory", END)
    return g.compile(checkpointer=checkpointer)


@asynccontextmanager
async def open_graph(agents: dict | None = None, checkpoint_path: Path | None = None):
    """Compile the graph with a persistent async SQLite checkpointer (short-term memory)."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    path = checkpoint_path or settings.checkpoint_db
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        yield await build_graph(saver, agents)


def run_config(user_id: str, thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60,
            "metadata": {"user_id": user_id}, "tags": ["wellness-demo", f"user:{user_id}"]}
