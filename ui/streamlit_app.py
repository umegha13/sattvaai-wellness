"""SattvaAI - the consumer-facing Streamlit UI for the wellness agents.

    uv run streamlit run ui/streamlit_app.py

Layout: banner (logo, motto, mission, quotes) on top, then a person bar (who's using Sattva); below it the tabs
Home (dashboard, or a welcome for new people) | Classes | Progress | Wrapped (year in review) | Me (profile + memories) |
Under the hood (full trace of the last turn, knowledge graph, evals, system status).
The chat docks on the right when opened from the floating 💬 button, with New conversation and Snap a meal inside it.

Visual pieces (CSS, cards, avatars, friendly step labels) live in ui/theme.py.
"""
from __future__ import annotations

import asyncio
import html
import json
import re
import queue
import sys
import threading
import time
import warnings
import uuid
from contextlib import AsyncExitStack
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app import db  # noqa: E402
from app.config import settings  # noqa: E402
from app.llm import MissingCredentials  # noqa: E402
from app.tracelog import LOG, LLMCalls, TraceLog, say, show  # noqa: E402

# Harmless noise from LangChain's structured output on OpenRouter; keeps the terminal trace readable.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

from ui import theme as T  # noqa: E402

st.set_page_config(page_title="SattvaAI · Personalized wellness, simplified", page_icon=str(T.ASSETS / "logo.svg"), layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)

# Chart roles (validated default palette, slot 1 + neutral text inks)
SERIES_1 = "#2F7D6D"  # Sattva brand teal (single series, so no categorical palette needed)
TEXT_SECONDARY = "#666666"
# Graph node colours: categorical slots in fixed order, one per node label (legend shown alongside)
NODE_COLORS = {"Exercise": "#257de0", "Injury": "#f47230", "Muscle": "#00b894", "Equipment": "#f2a600",
               "ClassType": "#ee7fac", "BodyRegion": "#008a17", "Entity": "#6a4ce2"}
STREAM_NODES = {"agent_model", "merge_plan"}


# ===================================================================== async runtime
class Runtime:
    """One background event loop for the whole Streamlit process.

    The compiled graph, the async SQLite checkpointer and the OpenAI async clients all live on this
    loop, so they are created once and never cross event loops between reruns.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self._stack: AsyncExitStack | None = None
        self.graph = None
        self.error: str | None = None

    def call(self, coro, timeout: float | None = 300):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _open(self):
        from app.graph import open_graph

        self._stack = AsyncExitStack()
        self.graph = await self._stack.enter_async_context(open_graph())

    def ensure_graph(self):
        if self.graph is None and self.error is None:
            try:
                self.call(self._open(), timeout=120)
            except MissingCredentials as e:
                self.error = f"Missing credentials: {e}"
            except Exception as e:  # noqa: BLE001 - surface any startup failure in the UI
                self.error = f"{type(e).__name__}: {e}"
        return self.graph

    def stream(self, payload, config):
        """Run graph.astream on the loop; yield (ns, mode, chunk) in the Streamlit thread."""
        q: queue.Queue = queue.Queue()
        done = object()

        async def pump():
            try:
                async for item in self.graph.astream(payload, config, stream_mode=["messages", "updates"],
                                                     subgraphs=True):
                    q.put(item)
            except Exception as e:  # noqa: BLE001
                q.put(e)
            finally:
                q.put(done)

        asyncio.run_coroutine_threadsafe(pump(), self.loop)
        while True:
            item = q.get()
            if item is done:
                return
            if isinstance(item, Exception):
                raise item
            yield item


@st.cache_resource
def runtime() -> Runtime:
    return Runtime()


# ===================================================================== session state
ss = st.session_state
ss.setdefault("threads", {})  # user_id -> thread_id
ss.setdefault("traces", {})  # thread_id -> list of events for the latest turn
ss.setdefault("pending", {})  # thread_id -> interrupt payload
ss.setdefault("last_subgraph", None)
ss.setdefault("photo_estimate", None)

users = db.list_users()
if not users:
    st.error("No users found. Run `uv run python scripts/seed_sqlite.py` first.")
    st.stop()


NEW_PERSON = "__new__"
DIETS = ["omnivore", "vegetarian", "vegan", "pescatarian"]
LEVELS = ["beginner", "intermediate", "advanced"]
ALLERGENS = ["peanuts", "tree nuts", "dairy", "egg", "soy", "gluten", "fish", "shellfish", "sesame"]


@st.cache_data
def graph_names() -> tuple[list[str], list[str]]:
    """Equipment and injury names from the exercise graph, so the workout tools recognise them."""
    data = json.loads((ROOT / "data" / "graph" / "graph_data.json").read_text())
    pick = lambda key: [x["name"] if isinstance(x, dict) else x for x in data[key]]  # noqa: E731
    return pick("equipment"), pick("injuries")


def new_user_id(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "user"
    uid, n = base, 2
    while uid in taken:
        uid, n = f"{base}-{n}", n + 1
    return uid


def add_person_form(taken: set[str]) -> None:
    equipment, injuries = graph_names()
    st.markdown("### ➕ Add a person")
    st.caption("Sattva uses this profile as hard rules: allergies and diet filter every meal plan, "
               "injuries and equipment shape every workout. Likes and dislikes are learned as you chat.")
    with st.form("add-person"):
        name = st.text_input("Name")
        c1, c2 = st.columns(2)
        diet = c1.selectbox("Diet", DIETS)
        level = c2.selectbox("Fitness level", LEVELS)
        allergies = c1.multiselect("Food allergies", ALLERGENS)
        hurts = c2.multiselect("Current injuries", injuries)
        gear = st.multiselect("Equipment you have", equipment, default=["bodyweight", "mat"])
        goals = st.text_input("Goals (comma separated)", placeholder="lose 5 kg, run a 10k")
        kcal = c1.number_input("Daily calories (kcal)", 1200, 4500, 2000, step=50)
        protein = c2.number_input("Daily protein (g)", 40, 250, 100, step=5)
        if st.form_submit_button("Create profile", type="primary"):
            if not name.strip():
                st.error("Please enter a name.")
                return
            uid = new_user_id(name, taken)
            db.upsert_user(uid, name.strip(), {
                "diet": diet, "fitness_level": level, "food_allergies": allergies,
                "current_injuries": hurts, "equipment": gear,
                "goals": [g.strip() for g in goals.split(",") if g.strip()],
                "daily_kcal_target": int(kcal), "daily_protein_target_g": int(protein)})
            ss.select_user = uid
            st.rerun()


def thread_id(uid: str) -> str:
    if uid not in ss.threads:
        ss.threads[uid] = f"{uid}-{uuid.uuid4().hex[:6]}"
    return ss.threads[uid]


# ===================================================================== banner + person
names = {u["user_id"]: u["name"] for u in users}
ss.setdefault("chat_open", False)


def todays_quotes() -> list[tuple[str, str]]:
    """Two quotes, rotating daily."""
    i = date.today().toordinal() % len(T.QUOTES)
    return [T.QUOTES[i], T.QUOTES[(i + 1) % len(T.QUOTES)]]


st.markdown(T.banner(todays_quotes()), unsafe_allow_html=True)

with st.container(key="sana-personbar"):
    who_card, who_pick = st.columns([3, 1], vertical_alignment="center")
    if "select_user" in ss:  # set before the widget is drawn, e.g. right after adding a person
        ss.who = ss.pop("select_user")
    uid = who_pick.selectbox("Who's using Sattva?", [*names, NEW_PERSON], key="who",
                             format_func=lambda u: names.get(u, "➕ Add a person"))
    if uid != NEW_PERSON:
        prof = db.get_profile(uid)
        who_card.markdown(T.person_bar(names[uid], f'{prof["diet"].title()} · {prof["fitness_level"]}'),
                          unsafe_allow_html=True)

if uid == NEW_PERSON:
    add_person_form(set(names))
    st.stop()
person = names[uid]
tid = thread_id(uid)


def meal_photo() -> None:
    """Snap a meal: estimate macros from a photo, then log it."""
    st.caption("Upload a photo and Sattva estimates the macros.")
    photo = st.file_uploader("Meal photo", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    if photo and st.button("Estimate macros", width="stretch"):
        try:
            from app.vision import estimate_meal

            with st.spinner("Looking at your plate…"):
                ss.photo_estimate = estimate_meal(photo.getvalue(), photo.type or "image/jpeg")
        except MissingCredentials as e:
            st.error(str(e))
        except Exception as e:  # noqa: BLE001 - e.g. the model has no vision support
            st.error(f"Photo estimates need a vision-capable model. ({type(e).__name__})")
    est = ss.photo_estimate
    if est:
        st.write(f"**{est['description']}** (confidence {est['confidence']:.0%})")
        st.dataframe(pd.DataFrame(est["items"]), hide_index=True, width="stretch")
        t = est["totals"]
        st.write(f"{t['kcal']:.0f} kcal · {t['protein_g']:.0f} g protein · "
                 f"{t['carbs_g']:.0f} g carbs · {t['fat_g']:.0f} g fat")
        if est["allergens"]:
            st.warning("Contains: " + ", ".join(est["allergens"]))
        if st.button("Log this meal", width="stretch"):
            db.log_meal(uid, est["description"], est["items"], t)
            ss.photo_estimate = None
            st.success("Logged. See the Progress tab.")


# ===================================================================== trace rendering
def _artifact_view(art: dict) -> None:
    kind = art.get("kind")
    if kind == "rag":
        st.caption(f"Pinecone · mode `{art.get('mode')}` · filter `{json.dumps(art.get('filter'))}`")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Before rerank** (hybrid scores)")
            st.dataframe(pd.DataFrame(art.get("before_rerank", [])), hide_index=True, width="stretch")
        with c2:
            st.markdown("**After rerank**")
            st.dataframe(pd.DataFrame([{"id": h["id"], "title": h["metadata"].get("title"),
                                        "rerank_score": h.get("rerank_score"), "score": h["score"]}
                                       for h in art.get("results", [])]),
                         hide_index=True, width="stretch")
    elif kind in ("cypher", "graphrag", "vector"):
        label = {"cypher": "Fixed Cypher (tool)", "graphrag": "LLM-generated Cypher (GraphRAG)",
                 "vector": "Neo4j vector index"}[kind]
        st.caption(f"{label} · {art.get('rows')} rows")
        st.code(art.get("cypher") or art.get("query") or "", language="cypher")
        if art.get("params"):
            st.json(art["params"], expanded=False)
    elif kind == "meal_plan":
        rep = art.get("report", {})
        st.write("✅ plan accepted" if rep.get("ok") else "❌ plan rejected by validator")
        if rep.get("errors"):
            st.write(rep["errors"][:10])
        if rep.get("days"):
            st.dataframe(pd.DataFrame(rep["days"]), hide_index=True, width="stretch")


def render_event(ev: dict) -> None:
    t = ev.get("type")
    if t == "guardrail":
        icon = {"ok": "🟢", "red_flag": "🛑", "out_of_scope": "🚫"}.get(ev["verdict"], "•")
        st.markdown(f"{icon} **Guardrail**: `{ev['verdict']}`. {ev.get('reason', '')}")
    elif t == "memory_read":
        hits = ev.get("hits", [])
        with st.expander(f"🧠 Memory read: {len(hits)} Mem0 hits" + ("" if ev.get("enabled") else " (Mem0 off)")):
            for h in hits:
                st.write(f"- {h['memory']}  _(score {h.get('score') or 0:.2f})_")
            st.caption("Hard constraints (SQLite profile)")
            st.json(ev.get("profile", {}), expanded=False)
    elif t == "route":
        st.markdown(f"🔀 **Supervisor** hop {ev['hop']} → `{ev['next']}`. {ev.get('reason', '')}")
    elif t == "parallel_part":
        st.markdown(f"⚡ Parallel part done: `{ev['agent']}` ({ev['chars']} chars)")
    elif t == "merge":
        st.markdown(f"🧩 Merged plan parts: {', '.join(ev['parts'])}")
    elif t == "tool_call":
        st.markdown(f"🔧 `{ev['agent']}` → **{ev['name']}**")
        st.code(json.dumps(ev["args"], indent=1)[:1500], language="json")
    elif t == "tool_result":
        with st.expander(f"↩️ {ev['name']} result" + (f" · {ev['artifact'].get('kind')}" if ev.get("artifact") else "")):
            if ev.get("artifact"):
                _artifact_view(ev["artifact"])
            st.text(str(ev["content"])[:2000])
    elif t == "interrupt":
        st.markdown(f"⏸️ **Waiting for approval**: `{ev['action']}`")
    elif t == "memory_write":
        w = ev.get("written", [])
        with st.expander(f"💾 Memory write: {len(w)} change(s)" + ("" if ev.get("enabled") else " (Mem0 off)")):
            for m in w:
                st.write(f"- **{m.get('event')}**: {m.get('memory')}")
    elif t == "constraint_promoted":
        st.success(f"🔒 Promoted to profile: {json.dumps(ev['changes'])}")
    elif t == "error":
        st.error(ev["message"])


def collect(ns, mode, chunk, events: list, on_token, seen: set | None = None) -> None:
    """Turn one astream item into trace events (and stream tokens).

    An agent sub-graph hands its whole message list back to the parent graph when it finishes,
    so the same tool call shows up in several updates. `seen` holds tool-call ids already shown."""
    seen = set() if seen is None else seen
    if mode == "messages":
        msg, meta = chunk
        if (isinstance(msg, AIMessageChunk) and isinstance(msg.content, str) and msg.content
                and meta.get("langgraph_node") in STREAM_NODES
                and not any(str(n).startswith(("meal_part", "workout_part")) for n in ns)):
            on_token(msg.content)
        return
    agent = next((str(n).split(":")[0] for n in ns), "")
    for node, upd in (chunk or {}).items():
        if node == "__interrupt__":
            for intr in upd:
                ss.pending[tid] = intr.value
                events.append({"type": "interrupt", "action": intr.value.get("action")})
            continue
        if not isinstance(upd, dict):
            continue
        for ev in upd.get("trace", []) or []:
            if ev.get("type") == "__reset__":
                events.clear()
            else:
                events.append(ev)
        for m in upd.get("messages", []) or []:
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    key = ("call", tc.get("id") or f"{tc['name']}{tc['args']}")
                    if key in seen:
                        continue
                    seen.add(key)
                    events.append({"type": "tool_call", "agent": agent or m.name, "name": tc["name"],
                                   "args": tc["args"]})
            elif isinstance(m, ToolMessage):
                key = ("result", m.tool_call_id)
                if key in seen:
                    continue
                seen.add(key)
                art = m.artifact if isinstance(m.artifact, dict) else None
                events.append({"type": "tool_result", "name": m.name, "content": m.content, "artifact": art})
                if art and art.get("subgraph", {}).get("nodes"):
                    ss.last_subgraph = {"title": f"{m.name}", "cypher": art.get("cypher") or art.get("query"),
                                        **art["subgraph"]}


def run_turn(payload, chat_box) -> None:
    """Stream one turn. The chat shows friendly progress; the full trace is kept for Under the hood."""
    rt = runtime()
    from app.graph import _final_answer, run_config

    log = TraceLog(uid, tid, source="ui")
    calls = LLMCalls(log)
    config = run_config(uid, tid) | {"callbacks": [calls]}
    events: list = ss.traces.setdefault(tid, [])
    if isinstance(payload, Command):
        log({"type": "approval", "approved": payload.resume["approved"]})
    else:
        events.clear()
        question = payload["messages"][-1].content
        say("b", f"\n👤 {uid}: {question}")
        log({"type": "question", "text": question})
    t0 = time.time()
    ss.pending.pop(tid, None)
    with chat_box:
        with st.chat_message("assistant", avatar=T.agent_avatar("supervisor")):
            status = st.status("Sattva is thinking…", expanded=False)
            placeholder = st.empty()
    buf: list[str] = []

    def on_token(tok: str):
        buf.append(tok)
        placeholder.markdown("".join(buf) + "▌")

    n_seen = 0
    seen_calls: set = set()
    try:
        for ns, mode, chunk in rt.stream(payload, config):
            collect(ns, mode, chunk, events, on_token, seen_calls)
            for ev in events[n_seen:]:
                show(ev, ev.get("agent", ""))
                log(ev)
                label = T.step_label(ev)
                if label:
                    status.update(label=label + "…")
                    status.write(label)
            n_seen = len(events)
    except MissingCredentials as e:
        events.append({"type": "error", "message": f"Missing credentials: {e}"})
    except Exception as e:  # noqa: BLE001
        events.append({"type": "error", "message": f"{type(e).__name__}: {e}"})
    for ev in events[n_seen:]:
        show(ev, ev.get("agent", ""))
        log(ev)
    state = rt.call(rt.ensure_graph().aget_state(config))
    reply = _final_answer(state.values.get("messages", [])) if state else ""
    secs = time.time() - t0
    say("dim", f"🌿 Sattva replied · {secs:.0f}s · {calls.count} LLM calls · logged to {LOG}")
    log({"type": "reply", "text": reply, "seconds": round(secs, 1), "llm_calls": calls.count})
    st.rerun()


def render_message(m) -> None:
    if isinstance(m, HumanMessage):
        with st.chat_message("user", avatar=T.person_avatar_path(person)):
            st.markdown(m.content)
    elif isinstance(m, AIMessage) and m.content and not m.tool_calls:
        with st.chat_message("assistant", avatar=T.agent_avatar(m.name)):
            st.markdown(T.agent_badge(m.name), unsafe_allow_html=True)
            st.markdown(m.content)


def today_stats() -> list[str]:
    today = date.today().isoformat()
    nut = next((r for r in db.daily_nutrition(uid, 1) if str(r.get("day")) == today), {})
    kcal, protein = nut.get("kcal") or 0, nut.get("protein_g") or 0
    kt, pt = prof.get("daily_kcal_target") or 0, prof.get("daily_protein_target_g") or 0
    week = db.progress_summary(uid, 7)
    nxt = next(iter(db.my_bookings(uid)), None)
    nxt_val, nxt_sub = ("Nothing booked", "Ask Sattva to find a class")
    if nxt:
        when = datetime.fromisoformat(nxt["starts_at"])
        nxt_val, nxt_sub = nxt.get("name", "Class"), f"{when:%a %d %b · %H:%M}"
    return [
        T.stat_card("Calories today", f"{kcal:,.0f}", f"of {kt:,.0f} kcal" if kt else "", kcal / kt if kt else None,
                    "#E8846B"),
        T.stat_card("Protein today", f"{protein:.0f} g", f"of {pt:.0f} g" if pt else "", protein / pt if pt else None,
                    "#3F8F50"),
        T.stat_card("Workouts this week", str(week["workouts"]), f"{week['workout_minutes']} active minutes"),
        T.stat_card("Next class", nxt_val, nxt_sub),
    ]


def has_activity() -> bool:
    return bool(db.meal_entries(uid, 28) or db.workouts(uid, 28) or db.daily_metrics(uid, 28)
                or db.my_bookings(uid))


def recent_activity(limit: int = 6) -> list[tuple[datetime, str]]:
    items = []
    for m in db.meal_entries(uid, 7):
        when = datetime.fromisoformat(m["logged_at"])
        items.append((when, T.activity_item("🍽️", m["description"], f"{when:%a %d %b · %H:%M}",
                                            f"{m['kcal'] or 0:.0f} kcal · {m['protein_g'] or 0:.0f} g protein")))
    for w in db.workouts(uid, 7):
        when = datetime.fromisoformat(w["day"])
        items.append((when, T.activity_item("🏋️", str(w["workout_type"]).title(), f"{when:%a %d %b}",
                                            f"{w['minutes']} min" + (f" · {w['notes']}" if w.get("notes") else ""))))
    items.sort(key=lambda x: x[0], reverse=True)
    return items[:limit]


def home_dashboard(first: str) -> None:
    st.markdown(T.greeting_line(first, prof.get("goals") or []), unsafe_allow_html=True)
    cards = today_stats()
    per_row = 2 if ss.chat_open else 4
    for i in range(0, len(cards), per_row):
        for col, card in zip(st.columns(per_row), cards[i:i + per_row]):
            col.markdown(card, unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1, 1.2], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**📅 Coming up**")
            mine = db.my_bookings(uid)[:3]
            if not mine:
                st.caption("No classes booked. Browse the Classes tab or ask Sattva.")
            for b in mine:
                when = datetime.fromisoformat(b["starts_at"])
                st.markdown(T.activity_item(T.CLASS_EMOJI.get(b.get("class_type", ""), "✨"), b["name"],
                                            f"{when:%a %d %b · %H:%M}", f"{b['instructor']} · {b['room']}"),
                            unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown("**🕒 Recent activity** · last 7 days")
            feed = recent_activity()
            if not feed:
                st.caption("Nothing logged this week. Tell Sattva what you ate or how you trained.")
            st.markdown("".join(h for _, h in feed), unsafe_allow_html=True)


def home_welcome(first: str) -> None:
    st.markdown(T.welcome(first), unsafe_allow_html=True)
    st.markdown("#### What Sattva can do for you")
    per_row = 2 if ss.chat_open else 4
    for i in range(0, len(T.FEATURES), per_row):
        for col, (icon, title, text) in zip(st.columns(per_row), T.FEATURES[i:i + per_row]):
            col.markdown(T.feature_card(icon, title, text), unsafe_allow_html=True)
    st.caption("To get started, open the chat with the 💬 button at the bottom right. "
               "Your diet, allergies, injuries and equipment are in the 👤 Me tab: Sattva treats them as hard rules, "
               "and learns your likes and dislikes as you chat.")


def chat_panel() -> None:
    """The docked chat on the right: conversation, approvals, message box, meal photo."""
    with st.container(key="sana-chat"):
        head, close = st.columns([5, 1], vertical_alignment="center")
        head.markdown(f'<div class="sana-chat-title">💬 Chat with Sattva</div>'
                      f'<div class="sana-muted">Talking with {html.escape(person)}</div>', unsafe_allow_html=True)
        if close.button("✕", key="chat-close", help="Close the chat"):
            ss.chat_open = False
            st.rerun()
        c1, c2 = st.columns(2)
        if c1.button("✨ New conversation", width="stretch",
                     help="Clears this chat. Sattva still remembers the profile and preferences."):
            ss.threads[uid] = f"{uid}-{uuid.uuid4().hex[:6]}"
            ss.new_chat_notice = True
            st.rerun()
        with c2.popover("📷 Snap a meal", width="stretch"):
            meal_photo()
        if ss.pop("new_chat_notice", False):
            st.toast(f"Cleared the chat for {person}. Sattva still remembers their profile and preferences.", icon="✨")

        rt = runtime()
        graph = rt.ensure_graph()
        if graph is None:
            st.warning(f"Sattva can't chat right now. {rt.error}\n\nCheck `.env` (see `.env.example`) and restart. "
                       "Classes, Progress and Me still work.")
            return
        from app.graph import run_config

        first = person.split()[0]
        state = rt.call(graph.aget_state(run_config(uid, tid)))
        msgs = state.values.get("messages", []) if state else []
        # Empty chat: no fixed height, so the message box sits right under the greeting.
        # Once there's history, scroll inside a box short enough to keep the input on screen.
        chat_box = st.container(height=460 if msgs else "content", border=False)
        clicked = None
        with chat_box:
            if not msgs:
                with st.chat_message("assistant", avatar=T.agent_avatar("supervisor")):
                    st.markdown(T.agent_badge("supervisor"), unsafe_allow_html=True)
                    st.markdown(f"Hi {first}! I'm **Sattva**. I can book classes, plan your meals and workouts, "
                                "keep track of your progress, and help you work around aches and injuries. "
                                "What would you like to do today?")
            for m in msgs:
                render_message(m)
            errors = [ev for ev in ss.traces.get(tid, []) if ev.get("type") == "error"]
            for ev in errors:
                st.error(f"Something went wrong: {ev['message']}")
            # If a turn ends without any text (e.g. a model or network hiccup), say so instead of going quiet.
            human_idx = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=None)
            answered = human_idx is not None and any(
                isinstance(m, AIMessage) and m.content and not m.tool_calls for m in msgs[human_idx + 1:])
            if human_idx is not None and not answered and not errors and not (state and state.tasks):
                with st.chat_message("assistant", avatar=T.agent_avatar("supervisor")):
                    st.markdown("Hmm, I lost my train of thought on that one. Could you try again?")
                    if st.button("🔁 Try again", key=f"retry-{len(msgs)}"):
                        clicked = msgs[human_idx].content

        # pending approval (also restored after a page refresh)
        if tid not in ss.pending and state and state.tasks:
            for t in state.tasks:
                for intr in t.interrupts:
                    ss.pending[tid] = intr.value
        pending = ss.pending.get(tid)
        approve = reject = False
        if pending:
            d = pending.get("details") or {}
            verb = "Book" if pending["action"] == "book_session" else "Cancel"
            with st.container(border=True):
                if d.get("starts_at"):
                    when = datetime.fromisoformat(d["starts_at"])
                    st.markdown(f"#### {verb} **{d.get('name', 'this class')}**?")
                    st.markdown(f"{when:%A %d %B, %H:%M} · {d.get('instructor', '')} · {d.get('room', '')}"
                                + (f" · {d['spots_left']} spots left" if d.get("spots_left") is not None else ""))
                else:
                    st.markdown(f"#### {verb} this?")
                    st.json(pending.get("args"))
                c1, c2 = st.columns(2)
                approve = c1.button(f"✅ Yes, {verb.lower()} it", type="primary", width="stretch")
                reject = c2.button("Not now", width="stretch")
        typed = st.chat_input("Message Sattva…", disabled=bool(pending))
        if not msgs:  # suggested questions under the message bar on a fresh chat
            st.caption("Or try one of these:")
            for i, q in enumerate(T.SUGGESTIONS.get(uid, T.SUGGESTIONS["default"])):
                if st.button(q, key=f"sugg-{i}", width="stretch"):
                    clicked = q
        prompt = typed or clicked

        if pending and (approve or reject):
            run_turn(Command(resume={"approved": bool(approve)}), chat_box)
        if prompt:
            with chat_box:
                with st.chat_message("user", avatar=T.person_avatar_path(person)):
                    st.markdown(prompt)
            run_turn({"messages": [HumanMessage(prompt)], "user_id": uid}, chat_box)


# ===================================================================== layout
# A booking waiting for approval lives in the chat, so make sure the chat is showing.
if ss.pending.get(tid):
    ss.chat_open = True
if ss.chat_open:
    main_col, chat_col = st.columns([1.75, 1], gap="medium")
else:
    main_col, chat_col = st.container(), None
with main_col:
    tab_home, tab_classes, tab_prog, tab_wrap, tab_me, tab_hood = st.tabs(
        ["🌿 Home", "📅 Classes", "📈 Progress", "🎁 Wrapped", "👤 Me", "🔍 Under the hood"])

# ---------------------------------------------------------------- home: activity, or a welcome for new people
with tab_home:
    first = person.split()[0]
    if has_activity():
        home_dashboard(first)
    else:
        home_welcome(first)

# ---------------------------------------------------------------- classes
with tab_classes:
    mine = db.my_bookings(uid)
    st.subheader("Your upcoming classes")
    if not mine:
        st.caption("Nothing booked yet. Pick a class below, or ask Sattva.")
    else:
        bcols = st.columns(3)
        for i, b in enumerate(mine):
            with bcols[i % 3]:
                st.markdown(T.class_card(b, booked=True), unsafe_allow_html=True)
                if st.button("Cancel booking", key=f"cancel-{b['booking_id']}", width="stretch"):
                    db.cancel_booking(b["booking_id"], uid)
                    st.toast("Booking cancelled")
                    st.rerun()

    st.subheader("Find a class")
    today = date.today()
    weeks_ahead = 3  # sessions are generated 4 weeks ahead
    offset = ss.setdefault("class_week", 0)  # 0 = the next 7 days starting today
    week = today + timedelta(weeks=offset)
    last_day = week + timedelta(days=6)
    nav_prev, nav_label, nav_next = st.columns([1, 4, 1], vertical_alignment="center")
    if nav_prev.button("◀ Previous", width="stretch", disabled=offset <= 0):
        ss.class_week = offset - 1
        st.rerun()
    if nav_next.button("Next ▶", width="stretch", disabled=offset >= weeks_ahead):
        ss.class_week = offset + 1
        st.rerun()
    nav_label.markdown(f"<div style='text-align:center;font-weight:700'>{week:%a %d %b} – {last_day:%a %d %b}"
                       f"{' · next 7 days' if offset == 0 else ''}</div>", unsafe_allow_html=True)
    types = st.pills("Type", db.class_types(), selection_mode="multi",
                     format_func=lambda c: f"{T.CLASS_EMOJI.get(c, '')} {c}")

    now = datetime.now().isoformat(timespec="minutes")
    sessions = [x for x in db.list_sessions(week.isoformat(), last_day.isoformat()) if x["starts_at"] > now]
    if types:
        sessions = [x for x in sessions if x.get("class_type") in types]
    booked = {b["session_id"] for b in mine}
    by_day: dict[date, list] = {}
    for sess in sessions:
        by_day.setdefault(datetime.fromisoformat(sess["starts_at"]).date(), []).append(sess)

    for i, col in enumerate(st.columns(7, gap="small")):
        day = week + timedelta(days=i)
        with col:
            st.markdown(T.day_header(day, today), unsafe_allow_html=True)
            if not by_day.get(day):
                st.markdown('<div class="sana-day-empty">No classes</div>', unsafe_allow_html=True)
            for sess in by_day.get(day, []):
                sid = sess["session_id"]
                st.markdown(T.class_slot(sess, booked=sid in booked), unsafe_allow_html=True)
                if sid in booked:
                    continue
                if st.button("Book", key=f"book-{sid}", width="stretch",
                             disabled=(sess.get("spots_left") or 0) <= 0):
                    try:
                        db.book_session(uid, sid)
                        st.toast(f"Booked {sess['name']} 🎉")
                    except db.BookingError as e:
                        st.toast(str(e))
                    st.rerun()
    if not sessions:
        st.info("No classes match these days. Try the next week or another type.")

# ---------------------------------------------------------------- progress
with tab_prog:
    prof = db.get_profile(uid)
    days = st.segmented_control("Range", [7, 14, 28], default=14, format_func=lambda d: f"{d} days") or 14
    summ = db.progress_summary(uid, days)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg kcal / day", summ["avg_daily_kcal"] or "—",
              None if summ["avg_kcal_vs_target"] is None else f"{summ['avg_kcal_vs_target']:+} vs target",
              delta_color="off")
    k2.metric("Avg protein / day", f"{summ['avg_daily_protein_g'] or '—'} g", f"target {summ['protein_target_g']} g",
              delta_color="off")
    k3.metric("Workouts", summ["workouts"], f"{summ['workout_minutes']} min", delta_color="off")
    wdelta = (None if summ["weight_start_kg"] is None
              else f"{summ['weight_latest_kg'] - summ['weight_start_kg']:+.1f} kg")
    k4.metric("Weight", f"{summ['weight_latest_kg']:.1f} kg" if summ["weight_latest_kg"] else "—", wdelta,
              delta_color="off")

    def bars_vs_target(df: pd.DataFrame, field: str, title: str, target: float | None, unit: str):
        base = alt.Chart(df).encode(x=alt.X("day:T", title=None, axis=alt.Axis(format="%b %d", grid=False)))
        bars = base.mark_bar(color=SERIES_1, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=14).encode(
            y=alt.Y(f"{field}:Q", title=unit, axis=alt.Axis(gridOpacity=0.3)),
            tooltip=[alt.Tooltip("day:T", format="%a %b %d"), alt.Tooltip(f"{field}:Q", title=title)])
        layers = [bars]
        if target:
            tdf = pd.DataFrame({"target": [target]})
            rule = alt.Chart(tdf).mark_rule(color=TEXT_SECONDARY, strokeDash=[4, 4], strokeWidth=1.5).encode(
                y="target:Q")
            label = alt.Chart(tdf).mark_text(align="right", dx=-2, dy=-7, color=TEXT_SECONDARY).encode(
                y="target:Q", x=alt.value({"expr": "width"}), text=alt.value(f"target {target:g}"))
            layers += [rule, label]
        return alt.layer(*layers).properties(title=title, height=240)

    nut = pd.DataFrame(db.daily_nutrition(uid, days))
    g1, g2 = st.columns(2)
    if nut.empty:
        g1.info("No meals logged in this range.")
    else:
        g1.altair_chart(bars_vs_target(nut, "kcal", "Calories per day", prof["daily_kcal_target"], "kcal"),
                        width="stretch")
        g2.altair_chart(bars_vs_target(nut, "protein_g", "Protein per day", prof["daily_protein_target_g"], "g"),
                        width="stretch")

    wk = pd.DataFrame(db.workouts(uid, max(days, 28)))
    weight = pd.DataFrame(db.metric_series(uid, "weight_kg", max(days, 28)))
    g3, g4 = st.columns(2)
    if wk.empty:
        g3.info("No workouts logged.")
    else:
        wk["week"] = pd.to_datetime(wk["day"]).dt.to_period("W-SUN").dt.start_time
        per_week = wk.groupby("week").agg(workouts=("minutes", "size"), minutes=("minutes", "sum")).reset_index()
        g3.altair_chart(
            alt.Chart(per_week).mark_bar(color=SERIES_1, cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                         size=28).encode(
                x=alt.X("week:T", title="Week of", axis=alt.Axis(format="%b %d", grid=False)),
                y=alt.Y("workouts:Q", title="workouts", axis=alt.Axis(tickMinStep=1, gridOpacity=0.3)),
                tooltip=[alt.Tooltip("week:T", title="Week of", format="%b %d"), "workouts:Q", "minutes:Q"],
            ).properties(title="Workouts per week", height=240),
            width="stretch")
    if weight.empty:
        g4.info("No weight logged.")
    else:
        line = alt.Chart(weight).encode(
            x=alt.X("day:T", title=None, axis=alt.Axis(format="%b %d", grid=False)),
            y=alt.Y("value:Q", title="kg", scale=alt.Scale(zero=False), axis=alt.Axis(gridOpacity=0.3)),
            tooltip=[alt.Tooltip("day:T", format="%a %b %d"), alt.Tooltip("value:Q", title="kg", format=".1f")])
        g4.altair_chart(
            (line.mark_line(color=SERIES_1, strokeWidth=2)
             + line.mark_point(color=SERIES_1, filled=True, size=64, stroke="white", strokeWidth=2)
             ).properties(title="Weight trend", height=240),
            width="stretch")

    st.subheader("Your logs")
    st.caption("The entries behind the charts above. Entries are added when you tell Sattva what you ate, how you trained, or how you slept "
               "and felt, e.g. *\"I had oatmeal and 2 eggs\"* or *\"Ran 5 km in 30 minutes\"*.")
    log_meals, log_workouts, log_body = st.tabs(["🍽️ Meals", "🏋️ Workouts", "📏 Body & wellbeing"])
    with log_meals:
        st.caption("Each meal Sattva logged for you. Calories and macros are calculated in code from the "
                   "food table, not estimated by the AI.")
        meals = pd.DataFrame(db.meal_entries(uid, days))
        if meals.empty:
            st.info("No meals logged yet. Tell Sattva what you ate and it appears here.")
        else:
            meals["when"] = pd.to_datetime(meals["logged_at"])
            meals["foods"] = meals["items"].map(lambda its: ", ".join(
                f"{i.get('food')} {i.get('grams', 0):.0f} g" for i in its))
            st.dataframe(
                meals[["when", "description", "kcal", "protein_g", "carbs_g", "fat_g", "foods"]],
                hide_index=True, width="stretch",
                column_config={
                    "when": st.column_config.DatetimeColumn("When", format="ddd D MMM, HH:mm"),
                    "description": st.column_config.TextColumn("What you said", width="medium"),
                    "kcal": st.column_config.NumberColumn("Calories", format="%d kcal"),
                    "protein_g": st.column_config.NumberColumn("Protein", format="%d g"),
                    "carbs_g": st.column_config.NumberColumn("Carbs", format="%d g"),
                    "fat_g": st.column_config.NumberColumn("Fat", format="%d g"),
                    "foods": st.column_config.TextColumn("Foods matched", width="large"),
                })
        if not nut.empty:
            st.markdown("**Daily totals vs your targets**")
            daily = nut.sort_values("day", ascending=False)
            st.dataframe(
                daily[["day", "kcal", "protein_g", "carbs_g", "fat_g"]], hide_index=True, width="stretch",
                column_config={
                    "day": st.column_config.DateColumn("Day", format="ddd D MMM"),
                    "kcal": st.column_config.ProgressColumn(
                        "Calories", format="%d kcal", min_value=0,
                        max_value=float(max(prof["daily_kcal_target"], daily["kcal"].max())),
                        help=f"Target {prof['daily_kcal_target']} kcal"),
                    "protein_g": st.column_config.ProgressColumn(
                        "Protein", format="%d g", min_value=0,
                        max_value=float(max(prof["daily_protein_target_g"], daily["protein_g"].max())),
                        help=f"Target {prof['daily_protein_target_g']} g"),
                    "carbs_g": st.column_config.NumberColumn("Carbs", format="%d g"),
                    "fat_g": st.column_config.NumberColumn("Fat", format="%d g"),
                })
    with log_workouts:
        st.caption("Each workout you told Sattva about, newest first.")
        if wk.empty:
            st.info("No workouts logged yet. Tell Sattva how you trained and it appears here.")
        else:
            st.dataframe(
                wk.sort_values("day", ascending=False)[["day", "workout_type", "minutes", "notes"]],
                hide_index=True, width="stretch",
                column_config={
                    "day": st.column_config.DateColumn("Day", format="ddd D MMM"),
                    "workout_type": st.column_config.TextColumn("Workout"),
                    "minutes": st.column_config.NumberColumn("Duration", format="%d min"),
                    "notes": st.column_config.TextColumn("Notes", width="large"),
                })
    with log_body:
        st.caption("Weight, sleep, mood and water you reported to Sattva, one row per day "
                   "(the average if you logged more than once that day).")
        body = pd.DataFrame(db.daily_metrics(uid, max(days, 28)))
        if body.empty:
            st.info("Nothing logged yet. Try telling Sattva \"I slept 7 hours\" or \"I weigh 72 kg\".")
        else:
            for col in ("weight_kg", "sleep_h", "mood_1_5", "water_l"):
                if col not in body:
                    body[col] = None
            st.dataframe(
                body[["day", "weight_kg", "sleep_h", "mood_1_5", "water_l"]], hide_index=True, width="stretch",
                column_config={
                    "day": st.column_config.DateColumn("Day", format="ddd D MMM"),
                    "weight_kg": st.column_config.NumberColumn("Weight", format="%.1f kg"),
                    "sleep_h": st.column_config.NumberColumn("Sleep", format="%.1f h"),
                    "mood_1_5": st.column_config.ProgressColumn("Mood", format="%.0f / 5", min_value=0, max_value=5),
                    "water_l": st.column_config.NumberColumn("Water", format="%.1f L"),
                })

# ---------------------------------------------------------------- wrapped: the year in review
with tab_wrap:
    from app import wrapped

    w = wrapped.compute(uid)
    if not w["has_data"]:
        st.info(f"{person}'s Wrapped appears once there's something to look back on. "
                "Log a few meals, workouts or nights of sleep through the chat and check back.")
    else:
        slides = T.wrapped_slides(w)
        key = f"wrap-{uid}"
        i = min(ss.setdefault(key, 0), len(slides) - 1)
        st.markdown(slides[i], unsafe_allow_html=True)
        prev, dots, nxt = st.columns([1, 3, 1], vertical_alignment="center")
        if prev.button("◀ Back", key="wrap-prev", width="stretch", disabled=i == 0):
            ss[key] = i - 1
            st.rerun()
        dots.markdown('<div class="wr-dots">' + "".join("<b>●</b>" if j == i else "●" for j in range(len(slides)))
                      + "</div>", unsafe_allow_html=True)
        if nxt.button("Next ▶" if i < len(slides) - 1 else "↺ Replay", key="wrap-next", width="stretch"):
            ss[key] = i + 1 if i < len(slides) - 1 else 0
            st.rerun()
        st.caption(f"Built from {person}'s logs, bookings and chats with Sattva between {w['first_day']} and "
                   f"{w['last_day']}. No AI guesswork: every number is counted straight from the data.")

# ---------------------------------------------------------------- me: profile & memories
with tab_me:
    pc1, pc2 = st.columns([1, 1], gap="large")
    with pc1:
        st.subheader("About you")
        st.caption("Sattva always respects these, in every plan and booking.")
        rows = [("Food allergies", "food_allergies", "danger"), ("Medication allergies", "drug_allergies", "danger"),
                ("Current injuries", "current_injuries", "warn"), ("Goals", "goals", "good"),
                ("Dislikes", "dislikes", "neutral"), ("Equipment", "equipment", "neutral")]
        with st.container(border=True):
            st.markdown(f"**Diet:** {prof['diet'].title()} · **Level:** {prof['fitness_level']} · "
                        f"**Daily targets:** {prof['daily_kcal_target']} kcal, {prof['daily_protein_target_g']} g protein")
            for label, field, kind in rows:
                st.markdown(f"<div class='sana-muted' style='margin-top:.5rem'>{label}</div>"
                            + T.chips(prof.get(field) or [], kind), unsafe_allow_html=True)
        with st.expander("✏️ Edit profile"):
            for label, field, _ in rows:
                vals = prof.get(field) or []
                if vals:
                    st.caption(f"Remove from {label.lower()}")
                    rc = st.columns(4)
                    for i, v in enumerate(vals):
                        if rc[i % 4].button(f"✕ {v}", key=f"rm-{field}-{v}"):
                            db.remove_from_profile(uid, field, v)
                            st.rerun()
            with st.form("profile-edit"):
                f1, f2 = st.columns(2)
                diets = ["omnivore", "vegetarian", "vegan", "pescatarian"]
                diet = f1.selectbox("Diet", diets, index=diets.index(prof["diet"]) if prof["diet"] in diets else 0)
                levels = ["beginner", "intermediate", "advanced"]
                level = f2.selectbox("Fitness level", levels,
                                     index=levels.index(prof["fitness_level"]) if prof["fitness_level"] in levels else 0)
                kcal = f1.number_input("Daily kcal target", 1000, 5000, int(prof["daily_kcal_target"] or 2000), 50)
                protein = f2.number_input("Daily protein target (g)", 30, 300,
                                          int(prof["daily_protein_target_g"] or 100), 5)
                add_allergy = st.text_input("Add food allergy")
                add_injury = st.text_input("Add current injury")
                if st.form_submit_button("Save", type="primary"):
                    changes = {"diet": diet, "fitness_level": level, "daily_kcal_target": kcal,
                               "daily_protein_target_g": protein}
                    if add_allergy.strip():
                        changes["food_allergies"] = [add_allergy.strip().lower()]
                    if add_injury.strip():
                        changes["current_injuries"] = [add_injury.strip().lower()]
                    db.update_profile(uid, changes)
                    st.rerun()
    with pc2:
        st.subheader("What Sattva remembers")
        st.caption("Things Sattva picked up from your chats. Remove anything that's wrong or out of date.")
        from app.memory import memory

        mem = memory()
        if not mem.enabled:
            st.info("Memory is switched off (it needs Pinecone and a memory model).")
        else:
            try:
                items = mem.all(uid)
            except Exception as e:  # noqa: BLE001
                items = []
                st.error(f"{type(e).__name__}: {e}")
            if not items:
                st.caption("Nothing yet. Chat with Sattva and it will learn your preferences.")
            with st.container(border=True):
                for m in items:
                    mc1, mc2 = st.columns([8, 1])
                    mc1.markdown(f"💭 {m.get('memory')}")
                    if mc2.button("✕", key=f"mem-{m.get('id')}", help="Forget this"):
                        mem.delete(m["id"])
                        st.rerun()

# ---------------------------------------------------------------- under the hood
with tab_hood:
    st.caption("For the curious: everything that happened behind the scenes on your last message, "
               "plus the knowledge graph, eval results and system status.")
    hood_trace, tab_graph, tab_evals, hood_sys = st.tabs(
        ["🧭 Last turn", "🕸️ Knowledge graph", "🧪 Evals", "⚙️ System"])
    with hood_trace:
        evs = ss.traces.get(tid, [])
        if not evs:
            st.info("Send Sattva a message, then come back here to see the guardrail, memory lookups, routing, "
                    "tool calls (MCP, Pinecone, Neo4j) and memory writes for that turn.")
        else:
            st.caption("Guardrail → memory → supervisor → agents/tools → memory write")
            for ev in evs:
                render_event(ev)
    with hood_sys:
        provider_names = {"mistral": "Mistral API", "openrouter": "OpenRouter", "openai": "OpenAI", "ollama": "Ollama (local)"}
        provider = provider_names.get(settings.llm_provider, settings.llm_provider)
        rprovider = provider_names.get(settings.router_provider, settings.router_provider)
        st.markdown(f"**Agents:** `{settings.chat_model}` ({provider})  \n"
                    f"**Router & guardrail:** `{settings.router_model}` ({rprovider})  \n" +
                    (f"**Memory model:** `{settings.memory_llm_model}` (Ollama, local)  \n" if settings.memory_llm_provider == "ollama"
                     else f"**Memory model:** `{settings.router_model}` ({rprovider})  \n") +
                    f"**Embeddings:** `{settings.embedding_model}` ({settings.embedding_dims}-d)")
        for name, ok in [(provider, settings.has_llm), ("Pinecone", settings.has_pinecone),
                         ("Neo4j", settings.has_neo4j), ("LangSmith", bool(settings.langsmith_api_key))]:
            st.write(("✅ " if ok else "⚪ ") + name)
        st.caption(f"User `{uid}` · thread `{tid}`")

# ---------------------------------------------------------------- graph
with tab_graph:
    sg = ss.last_subgraph
    if not sg:
        st.info("Ask an injury or workout question in Chat. The Neo4j subgraph the agent used appears here.")
    else:
        from pyvis.network import Network

        st.caption(f"Subgraph from **{sg['title']}**: {len(sg['nodes'])} nodes, {len(sg['edges'])} relationships")
        net = Network(height="600px", width="100%", directed=True, bgcolor="#ffffff", font_color="#191919")
        net.barnes_hut(spring_length=140)
        for n in sg["nodes"]:
            net.add_node(n["id"], label=n["id"], title=n["label"], color=NODE_COLORS.get(n["label"], "#6a4ce2"),
                         shape="dot", size=14, borderWidth=2)
        for e in sg["edges"]:
            net.add_edge(e["source"], e["target"], label=e["rel"], title=e["rel"], color="#bbbbbb",
                         font={"size": 10, "color": "#666666"})
        components.html(net.generate_html(), height=620)
        present = sorted({n["label"] for n in sg["nodes"]})
        st.markdown(" ".join(f"<span style='color:{NODE_COLORS.get(lbl, '#6a4ce2')}'>●</span> {lbl}"
                             for lbl in present), unsafe_allow_html=True)
        if sg.get("cypher"):
            st.code(sg["cypher"], language="cypher")
        with st.expander("Relationships (table)"):
            st.dataframe(pd.DataFrame(sg["edges"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- evals
with tab_evals:
    res_path = ROOT / "evals" / "results.json"
    if not res_path.exists():
        st.info("No eval results yet. Run `uv run python -m evals.run` (needs credentials).")
    else:
        res = json.loads(res_path.read_text())
        st.caption(f"Run at {res.get('run_at')} · LangSmith experiments: {', '.join(res.get('experiments', [])) or '—'}")
        cols = st.columns(4)
        if "routing" in res:
            cols[0].metric("Routing accuracy", f"{res['routing']['accuracy']:.0%}", f"n={res['routing']['n']}",
                           delta_color="off")
        if "meal_constraints" in res:
            cols[1].metric("Allergen violations", res["meal_constraints"]["violations"],
                           f"{res['meal_constraints']['plans']} plans", delta_color="off")
        if "rag_vs_graphrag" in res:
            rv = res["rag_vs_graphrag"]["summary"]
            cols[2].metric("GraphRAG recall", f"{rv['graphrag']['recall']:.0%}",
                           f"RAG {rv['rag']['recall']:.0%}", delta_color="off")
            cols[3].metric("GraphRAG judge", f"{rv['graphrag']['judge']:.2f}", f"RAG {rv['rag']['judge']:.2f}",
                           delta_color="off")
        if "rag_vs_graphrag" in res:
            st.subheader("RAG (Pinecone) vs GraphRAG (Neo4j)")
            st.dataframe(pd.DataFrame(res["rag_vs_graphrag"]["rows"]), hide_index=True, width="stretch")
        if "retrieval" in res:
            st.subheader("Retrieval hit rate by search mode")
            st.dataframe(pd.DataFrame(res["retrieval"]["summary"]), hide_index=True, width="stretch")
        if "routing" in res and res["routing"].get("errors"):
            st.subheader("Routing misses")
            st.dataframe(pd.DataFrame(res["routing"]["errors"]), hide_index=True, width="stretch")


st.markdown(f'<div class="sana-footer">{T.BRAND} · {T.DISCLAIMER}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- the docked chat (or the button that opens it)
if chat_col is not None:
    with chat_col:
        chat_panel()
elif st.button("💬", key="chat-fab", help="Chat with Sattva"):
    ss.chat_open = True
    st.rerun()
