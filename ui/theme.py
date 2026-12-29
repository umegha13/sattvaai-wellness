"""Look & feel for the Sattva UI: brand constants, CSS, and small HTML building blocks.

Everything visual lives here so ui/streamlit_app.py stays about behaviour.
"""
from __future__ import annotations

import base64
import hashlib
import html
from datetime import datetime
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).parent / "assets"

BRAND = "SattvaAI"  # the company; the assistant itself is called Sattva
TAGLINE = "Your personal wellness team: classes, meals, training and recovery in one chat."
MOTTO = "Find your balance, one day at a time."
MISSION = ("Healthy habits should fit around your life, not the other way round. SattvaAI brings a small team of "
           "specialists (classes, nutrition, training and recovery) into one conversation that knows you.")
DISCLAIMER = "Sattva gives general wellness guidance, not medical advice."

QUOTES = [
    ("Take care of your body. It's the only place you have to live.", "Jim Rohn"),
    ("The groundwork of all happiness is health.", "Leigh Hunt"),
    ("Those who think they have no time for bodily exercise will sooner or later have to find time for illness.",
     "Edward Stanley"),
    ("Health is a state of complete physical, mental and social well-being, not merely the absence of disease.",
     "WHO Constitution"),
]

# What Sattva does, for the welcome screen.
FEATURES = [
    ("📅", "Book classes", "Find yoga, HIIT, spin or strength sessions that fit your level, and book them in one step."),
    ("🥗", "Plan meals", "Meal plans with exact grams that respect your diet, allergies and calorie target."),
    ("🏋️", "Train safely", "Workouts built from the equipment you have, steering clear of your injuries."),
    ("🩹", "Recover well", "Ask about aches and niggles. Sattva suggests what to avoid and gentle alternatives."),
]

# Each specialist is presented as part of Sattva's team.
AGENTS = {
    "booking":    {"label": "Classes",     "color": "#4E6FD8"},
    "meal":       {"label": "Nutrition",   "color": "#3F8F50"},
    "workout":    {"label": "Training",    "color": "#D0664A"},
    "coach":      {"label": "Recovery",    "color": "#7D5BC4"},
    "planner":    {"label": "Weekly plan", "color": "#B9861A"},
    "guardrail":  {"label": "Safety",      "color": "#C24B4B"},
    "supervisor": {"label": "Sattva",        "color": "#2F7D6D"},
}

CLASS_EMOJI = {"yoga": "🧘", "hiit": "⚡", "spin": "🚴", "pilates": "🤸", "strength": "🏋️",
               "mobility": "🌀", "boxing": "🥊", "aqua": "🌊"}

SUGGESTIONS = {
    "default": ["Show me yoga classes next week", "Plan my meals for tomorrow",
                "Build me a 3-day strength plan", "How am I doing this week?"],
    "priya": ["Plan my meals for tomorrow, high protein", "What should I eat before a long run?",
              "Show me yoga classes next week", "How am I doing this week?"],
    "marcus": ["My knee hurts when I run. What should I avoid?", "Build me a 3-day strength plan that's safe for my knee",
               "Find me a strength class this week", "I had oatmeal with banana and 2 eggs for breakfast"],
    "lena": ["I'm new to exercise. Where do I start?", "Plan a 1,600 kcal day for me",
             "Find a beginner class this week", "I slept 6 hours and feel stressed"],
}

# Friendly progress lines shown while a turn runs (the raw trace lives under "Under the hood").
TOOL_STEPS = {
    "list_classes": "Looking at the class schedule", "list_class_types": "Checking which classes we offer",
    "get_session": "Checking the class details", "book_session": "Getting your booking ready",
    "cancel_booking": "Preparing the cancellation", "my_bookings": "Looking up your bookings",
    "search_recipes": "Finding recipes that fit you", "find_foods": "Looking up foods",
    "nutrition_calc": "Crunching the numbers", "submit_meal_plan": "Double-checking your plan",
    "safe_exercises": "Picking exercises that are safe for you", "exercise_alternatives": "Finding alternatives",
    "rehab_exercises": "Finding rehab exercises", "find_graph_entities": "Matching what you described",
    "ask_knowledge_graph": "Consulting the exercise knowledge graph",
    "suitable_class_sessions": "Finding classes that suit you",
    "get_profile": "Reviewing your profile", "update_profile": "Updating your profile",
    "get_progress": "Looking at your recent progress", "log_meal": "Logging your meal",
    "log_workout": "Logging your workout", "log_metric": "Saving your check-in",
}


def step_label(ev: dict) -> str | None:
    t = ev.get("type")
    if t == "guardrail":
        return "Reading your message"
    if t == "memory_read":
        return "Remembering what I know about you"
    if t == "route" and ev.get("next") in AGENTS:
        return f"Bringing in the {AGENTS[ev['next']]['label']} specialist"
    if t == "route" and ev.get("next") == "plan_week":
        return "Asking Nutrition and Training to plan together"
    if t == "tool_call":
        return TOOL_STEPS.get(ev.get("name", ""), "Working on it")
    if t == "memory_write":
        return "Saving what I learned"
    return None


# ------------------------------------------------------------------ images
@lru_cache
def asset_uri(name: str) -> str:
    data = (ASSETS / name).read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(data).decode()


def agent_avatar(name: str | None) -> str:
    """Path usable as st.chat_message avatar."""
    key = name if name in AGENTS and (ASSETS / f"{name}.svg").exists() else "sana"
    return str(ASSETS / f"{key}.svg")


_AVATAR_COLORS = ["#E8846B", "#4E6FD8", "#3F8F50", "#7D5BC4", "#B9861A", "#2F7D6D"]


def person_avatar_svg(name: str, size: int = 44) -> str:
    initials = "".join(p[0] for p in name.split()[:2]).upper() or "?"
    c = _AVATAR_COLORS[int(hashlib.md5(name.encode()).hexdigest(), 16) % len(_AVATAR_COLORS)]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 44 44">'
            f'<circle cx="22" cy="22" r="22" fill="{c}"/>'
            f'<text x="50%" y="54%" text-anchor="middle" dominant-baseline="middle" fill="#fff" '
            f'font-family="system-ui, sans-serif" font-size="17" font-weight="600">{html.escape(initials)}</text></svg>')


def person_avatar_path(name: str) -> str:
    cache = ASSETS / ".avatars"
    cache.mkdir(exist_ok=True)
    p = cache / f"{hashlib.md5(name.encode()).hexdigest()[:10]}.svg"
    if not p.exists():
        p.write_text(person_avatar_svg(name))
    return str(p)


# ------------------------------------------------------------------ html blocks
def greeting(now: datetime | None = None) -> str:
    h = (now or datetime.now()).hour
    return "Good morning" if h < 12 else "Good afternoon" if h < 18 else "Good evening"


def hero(name: str, subtitle: str) -> str:
    return f"""
<div class="sana-hero" style="background-image:url('{asset_uri('hero.svg')}')">
  <div class="sana-hero-text">
    <div class="sana-eyebrow">{greeting()}</div>
    <h1>{html.escape(name)} 👋</h1>
    <p>{html.escape(subtitle)}</p>
  </div>
</div>"""


def banner(quotes: list[tuple[str, str]]) -> str:
    qs = "".join(f'<figure class="sana-quote"><blockquote>“{html.escape(q)}”</blockquote>'
                 f'<figcaption>{html.escape(who)}</figcaption></figure>' for q, who in quotes)
    return f"""
<div class="sana-banner">
  <div class="sana-banner-main">
    <div class="sana-banner-brand">
      <img src="{asset_uri('logo.svg')}" alt="SattvaAI logo" />
      <div class="sana-banner-name">{BRAND}<span>Personalized wellness, simplified</span></div>
    </div>
    <div class="sana-motto">{html.escape(MOTTO)}</div>
    <p class="sana-banner-mission">{html.escape(MISSION)}</p>
  </div>
  <div class="sana-quotes">{qs}</div>
</div>"""


def person_bar(name: str, detail: str) -> str:
    return (f'<div class="sana-personbar">{person_avatar_svg(name, 40)}<div><b>{html.escape(name)}</b>'
            f'<div class="sana-muted">{html.escape(detail)}</div></div></div>')


def greeting_line(name: str, goals: list[str]) -> str:
    sub = (f"Working towards: {chips(goals, 'good')}" if goals else html.escape(TAGLINE))
    return (f'<div class="sana-greet"><h2>{greeting()}, {html.escape(name)} 👋</h2>'
            f'<div class="sana-muted">{sub}</div></div>')


def welcome(name: str) -> str:
    return f"""
<div class="sana-welcome" style="background-image:url('{asset_uri('hero.svg')}')">
  <div class="sana-eyebrow">Welcome to SattvaAI</div>
  <h2>Hi {html.escape(name)}, glad you're here 🌱</h2>
  <p>Sattva is your wellness team in one chat. Tell it what you'd like to do and the right specialist picks it up,
  using your profile so every plan respects your diet, allergies, injuries and equipment.
  Once you start booking classes and logging meals or workouts, this page becomes your dashboard.</p>
</div>"""


def feature_card(icon: str, title: str, text: str) -> str:
    return (f'<div class="sana-card sana-feature"><div class="sana-feature-icon">{icon}</div>'
            f'<div class="sana-feature-title">{html.escape(title)}</div>'
            f'<div class="sana-muted">{html.escape(text)}</div></div>')


def activity_item(icon: str, title: str, when: str, detail: str = "") -> str:
    return (f'<div class="sana-act"><span class="sana-act-icon">{icon}</span><div>'
            f'<div class="sana-act-title">{html.escape(title)}</div>'
            f'<div class="sana-muted">{html.escape(when)}{" · " + html.escape(detail) if detail else ""}</div>'
            f'</div></div>')


def stat_card(label: str, value: str, sub: str = "", pct: float | None = None, color: str = "#2F7D6D") -> str:
    bar = ""
    if pct is not None:
        w = max(0, min(100, pct * 100))
        bar = (f'<div class="sana-meter" role="img" aria-label="{w:.0f}% of target">'
               f'<span style="width:{w:.0f}%;background:{color}"></span></div>')
    return (f'<div class="sana-card sana-stat"><div class="sana-stat-label">{html.escape(label)}</div>'
            f'<div class="sana-stat-value">{html.escape(value)}</div>{bar}'
            f'<div class="sana-stat-sub">{html.escape(sub)}</div></div>')


def chips(values: list[str], kind: str = "neutral") -> str:
    if not values:
        return '<span class="sana-muted">None</span>'
    return " ".join(f'<span class="sana-chip sana-chip-{kind}">{html.escape(v)}</span>' for v in values)


def agent_badge(name: str | None) -> str:
    meta = AGENTS.get(name or "", AGENTS["supervisor"])
    label = "Sattva" if meta["label"] == "Sattva" else f"Sattva · {meta['label']}"
    return f'<span class="sana-agent" style="color:{meta["color"]}">{label}</span>'


def class_card(s: dict, booked: bool = False) -> str:
    when = datetime.fromisoformat(s["starts_at"])
    spots = s.get("spots_left")
    spot_cls = "low" if spots is not None and spots <= 3 else "ok"
    pill = "You're in ✓" if booked else ("Full" if spots == 0 else f"{spots} spots left")
    emoji = CLASS_EMOJI.get(s.get("class_type", ""), "✨")
    return f"""
<div class="sana-card sana-class">
  <div class="sana-class-top"><span class="sana-class-emoji">{emoji}</span>
    <span class="sana-spots sana-spots-{spot_cls}">{pill}</span></div>
  <div class="sana-class-name">{html.escape(s.get('name', ''))}</div>
  <div class="sana-class-when">{when:%a %d %b} · {when:%H:%M} · {s.get('duration_min') or ''}{' min' if s.get('duration_min') else ''}</div>
  <div class="sana-class-meta">{html.escape(str(s.get('instructor', '')))} · {html.escape(str(s.get('room', '')))}
    · {html.escape(str(s.get('level', '')))}</div>
</div>"""


def class_slot(s: dict, booked: bool = False) -> str:
    """Compact class entry for the week calendar."""
    when = datetime.fromisoformat(s["starts_at"])
    spots = s.get("spots_left")
    if booked:
        status, cls = "You're in ✓", "booked"
    elif spots == 0:
        status, cls = "Full", "full"
    else:
        status, cls = f"{spots} left", "low" if spots is not None and spots <= 3 else "ok"
    emoji = CLASS_EMOJI.get(s.get("class_type", ""), "✨")
    mins = f" · {s['duration_min']} min" if s.get("duration_min") else ""
    return f"""
<div class="sana-slot sana-slot-{cls}">
  <div class="sana-slot-time">{when:%H:%M}{mins}</div>
  <div class="sana-slot-name">{emoji} {html.escape(s.get('name', ''))}</div>
  <div class="sana-slot-meta">{html.escape(str(s.get('instructor', '')))} · {html.escape(str(s.get('level', '')))}</div>
  <div class="sana-slot-status">{status}</div>
</div>"""


def day_header(d, today) -> str:
    cls = "today" if d == today else ("past" if d < today else "")
    return (f'<div class="sana-day sana-day-{cls}"><div class="sana-day-name">{d:%a}</div>'
            f'<div class="sana-day-date">{d:%d %b}</div></div>')


# ------------------------------------------------------------------ wrapped
def _slide(theme: str, kicker: str, big: str, line: str, extra: str = "") -> str:
    return (f'<div class="wr-slide wr-{theme}"><div class="wr-kicker">{kicker}</div>'
            f'<div class="wr-big">{big}</div><div class="wr-line">{line}</div>{extra}</div>')


def _facts(pairs: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="wr-fact"><div class="wr-fact-v">{html.escape(v)}</div>'
                    f'<div class="wr-fact-k">{html.escape(k)}</div></div>' for k, v in pairs if v)
    return f'<div class="wr-facts">{cells}</div>'


def _day(d: str | None) -> str:
    return datetime.fromisoformat(d).strftime("%d %b") if d else ""


def wrapped_slides(w: dict) -> list[str]:
    """Story slides for Sattva Wrapped. Every value is escaped; meal names come from logs."""
    e = html.escape
    first = e(w["name"].split()[0])
    mv, fd, rs, cl, ch = w["move"], w["food"], w["rest"], w["classes"], w["chat"]
    span = f"{_day(w['first_day'])} – {_day(w['last_day'])}"
    persona, persona_line = w["persona"]
    slides = [
        _slide("intro", f"Sattva Wrapped · {w['year']}", f"{first}, that's a wrap 🎁",
               f"Here's your year with Sattva, from your logs between {span}.",
               _facts([("active days", str(w["active_days"])), ("workouts", str(mv["workouts"])),
                       ("meals logged", str(fd["meals"]))])),
    ]
    if mv["workouts"]:
        hours = mv["minutes"] / 60
        slides.append(_slide(
            "move", "You moved", f"{mv['minutes']:,} minutes",
            f"That's {hours:.1f} hours across {mv['workouts']} workouts. "
            f"Your longest session was {mv['longest']} minutes.",
            _facts([("favourite", f"{CLASS_EMOJI.get(mv['favourite'], '💪')} {mv['favourite'].capitalize()}"),
                    ("of your minutes", f"{mv['favourite_share']}%"),
                    ("your power day", mv["best_weekday"] or "")])))
    if fd["meals"]:
        diff = fd["avg_kcal"] - fd["kcal_target"]
        vs = (f"{abs(diff):,} kcal {'over' if diff > 0 else 'under'} your {fd['kcal_target']:,} target"
              if fd["kcal_target"] else "")
        slides.append(_slide(
            "food", "You fuelled up", f"{fd['protein_g']:,} g of protein",
            f"Across {fd['meals']} meals on {fd['days_logged']} days. "
            f"You averaged {fd['avg_kcal']:,} kcal a day{', ' + vs if vs else ''}.",
            _facts([("protein target hit", f"{fd['protein_days_hit']} days"),
                    ("your go-to meal", fd["top_meal"] or ""),
                    ("protein champion", f"{fd['top_protein_meal']} ({fd['top_protein_g']} g)"
                     if fd["top_protein_meal"] else "")])))
    if rs["nights"]:
        wc = rs["weight_change"]
        slides.append(_slide(
            "rest", "You rested", f"{rs['avg_sleep']} h a night",
            f"{rs['nights_7h']} of {rs['nights']} nights hit 7 hours or more. "
            f"Your best was {rs['best_night']} h on {_day(rs['best_night_day'])}.",
            _facts([("weight change", f"{wc:+.1f} kg" if wc is not None else "")])))
    if cl["booked"] or ch["questions"]:
        slides.append(_slide(
            "chat", "You and Sattva", f"{ch['questions']} questions asked",
            (f"Your most trusted specialist: <b>{e(ch['top_specialist'])}</b>." if ch["top_specialist"]
             else "Ask Sattva anything about classes, food, training or recovery."),
            _facts([("classes booked", str(cl["booked"])),
                    ("favourite class", f"{CLASS_EMOJI.get(cl['favourite'], '')} {cl['favourite'].upper() if cl['favourite'] == 'hiit' else cl['favourite'].capitalize()}"
                     if cl["favourite"] else ""),
                    ("favourite coach", cl["instructor"] or "")])))
    slides.append(_slide(
        "persona", "Your 2026 wellness persona", e(persona), e(persona_line),
        f'<div class="wr-nudge"><b>For 2027:</b> {e(w["nudge"])}</div>'))
    return slides


CSS = """
<style>
:root { --sana-ink:#1E2B2A; --sana-muted:#6B7472; --sana-line:#E6DFD4; --sana-primary:#2F7D6D; }
.block-container { padding-top: 1.2rem; max-width: 1440px; }
h1, h2, h3 { letter-spacing: -0.01em; }
[data-testid="stSidebar"] { border-right: 1px solid var(--sana-line); }

/* brand */
.sana-brand { display:flex; gap:.7rem; align-items:center; margin:.2rem 0 1rem; }
.sana-brand img { width:44px; height:44px; }
.sana-brand-name { font-size:1.45rem; font-weight:700; color:var(--sana-ink); line-height:1.1; }
.sana-brand-tag { font-size:.8rem; color:var(--sana-muted); }

/* banner: brand, motto and mission on the left, quotes on the right */
.sana-banner { display:flex; gap:2rem; align-items:center; flex-wrap:wrap;
  background:linear-gradient(115deg,#E6F3EE 0%,#F5F0E6 55%,#FBE7DB 100%);
  border:1px solid var(--sana-line); border-radius:1.3rem; padding:1.5rem 1.8rem; margin-bottom:.9rem; }
.sana-banner-main { flex:1.6 1 26rem; }
.sana-banner-brand { display:flex; gap:.75rem; align-items:center; }
.sana-banner-brand img { width:52px; height:52px; flex:none; border-radius:14px;
  box-shadow:0 3px 8px rgba(31,102,86,.25); }
.sana-banner-name { font-size:1.6rem; font-weight:800; color:var(--sana-ink); line-height:1; letter-spacing:-.02em; }
.sana-banner-name span { font-size:.9rem; font-weight:500; color:var(--sana-primary); margin-left:.6rem;
  letter-spacing:0; }
.sana-motto { font-size:2.2rem; font-weight:800; color:#1F6656; line-height:1.15; margin:.9rem 0 .4rem;
  letter-spacing:-.02em; }
.sana-banner-mission { margin:0; color:#3D4A48; font-size:1rem; max-width:44rem; }
.sana-quotes { flex:1 1 18rem; display:flex; flex-direction:column; gap:.6rem; }
.sana-quote { margin:0; background:rgba(255,255,255,.7); border-left:3px solid #F4A261;
  border-radius:.6rem; padding:.6rem .9rem; }
.sana-quote blockquote { margin:0; font-style:italic; color:var(--sana-ink); font-size:.9rem; }
.sana-quote figcaption { color:var(--sana-muted); font-size:.75rem; margin-top:.2rem; }
.sana-quote figcaption::before { content:"— "; }

/* who's using: a slim bar under the banner */
.st-key-sana-personbar { border-bottom:1px solid var(--sana-line); padding-bottom:.5rem; margin-bottom:.3rem; }
.sana-personbar { display:flex; gap:.7rem; align-items:center; }
.sana-footer { text-align:center; color:var(--sana-muted); font-size:.8rem; margin:2rem 0 .5rem; }

/* home */
.sana-greet h2 { margin:.2rem 0 .1rem; padding:0; }
.sana-greet { margin-bottom:.8rem; }
.sana-feature { min-height:170px; margin-bottom:.5rem; }
.sana-feature-icon { font-size:1.7rem; }
.sana-feature-title { font-weight:700; font-size:1.05rem; margin:.3rem 0 .2rem; color:var(--sana-ink); }
.sana-welcome { border-radius:1.2rem; padding:1.4rem 1.6rem; margin-bottom:1rem; border:1px solid var(--sana-line);
  background-color:#fff; background-repeat:no-repeat; background-position:right center; background-size:cover; }
.sana-welcome p { max-width:58%; color:#3D4A48; }
.sana-welcome h2 { margin:0 0 .3rem; padding:0; }
.sana-act { display:flex; gap:.7rem; align-items:flex-start; padding:.5rem 0; border-bottom:1px solid #F0EBE3; }
.sana-act:last-child { border-bottom:none; }
.sana-act-icon { font-size:1.2rem; width:1.6rem; text-align:center; }
.sana-act-title { font-weight:600; color:var(--sana-ink); font-size:.92rem; }

/* docked chat panel */
[data-testid="stColumn"]:has(.st-key-sana-chat) { position:sticky; top:3.2rem; align-self:flex-start; }
.st-key-sana-chat { background:#FBF8F3; border:1px solid var(--sana-line); border-radius:1.2rem; padding:.9rem; }
.sana-chat-title { font-weight:700; font-size:1.1rem; color:var(--sana-ink); }
/* floating chat button, bottom right */
.st-key-chat-fab { position:fixed; right:1.8rem; bottom:1.6rem; z-index:1000; width:auto !important; }
.st-key-chat-fab button { width:62px; height:62px; min-height:62px; border-radius:50%; padding:0;
  background:var(--sana-primary); color:#fff; border:none; box-shadow:0 6px 18px rgba(31,102,86,.35); }
.st-key-chat-fab button p { font-size:1.7rem; line-height:1; }
.st-key-chat-fab button:hover { background:#256B5D; color:#fff; }

/* hero */
.sana-hero { border-radius:1.2rem; min-height:170px; background-size:cover; background-position:right center;
  display:flex; align-items:center; padding:1.4rem 1.8rem; margin-bottom:1rem; border:1px solid var(--sana-line); }
.sana-hero-text { max-width:58%; }
.sana-hero h1 { margin:0; padding:0; font-size:2.1rem; color:var(--sana-ink); }
.sana-hero p { margin:.3rem 0 0; color:#3D4A48; font-size:1rem; }
.sana-eyebrow { text-transform:uppercase; letter-spacing:.08em; font-size:.75rem; color:var(--sana-primary); font-weight:600; }

/* cards */
.sana-card { background:#fff; border:1px solid var(--sana-line); border-radius:1rem; padding:1rem 1.1rem;
  box-shadow:0 1px 2px rgba(30,43,42,.04); }
.sana-stat-label { font-size:.8rem; color:var(--sana-muted); }
.sana-stat-value { font-size:1.55rem; font-weight:700; color:var(--sana-ink); margin:.15rem 0 .35rem; }
.sana-stat-sub { font-size:.8rem; color:var(--sana-muted); min-height:1.1em; }
.sana-meter { height:6px; background:#EFEAE2; border-radius:99px; overflow:hidden; margin-bottom:.4rem; }
.sana-meter span { display:block; height:100%; border-radius:99px; }

/* chips */
.sana-chip { display:inline-block; padding:.18rem .65rem; border-radius:99px; font-size:.82rem; margin:0 .25rem .35rem 0;
  border:1px solid var(--sana-line); background:#fff; color:var(--sana-ink); }
.sana-chip-danger { background:#FBE7E7; border-color:#F2C9C9; color:#8E2F2F; }
.sana-chip-warn { background:#FDF3DC; border-color:#F1DDAA; color:#7A5A0E; }
.sana-chip-good { background:#E3F1ED; border-color:#C3E0D7; color:#1F5C50; }
.sana-muted { color:var(--sana-muted); font-size:.85rem; }

/* chat */
[data-testid="stChatMessage"] { background:#fff; border:1px solid var(--sana-line); border-radius:1rem;
  padding:.8rem 1rem; margin-bottom:.6rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background:#EEF6F3; border-color:#D3E8E1; }
.sana-agent { font-size:.78rem; font-weight:600; letter-spacing:.02em; }
[data-testid="stChatInput"] { border-radius:1rem; }

/* classes */
.sana-class { min-height:150px; margin-bottom:.4rem; }

/* week calendar */
.sana-day { text-align:center; padding:.45rem 0; border-radius:.7rem; margin-bottom:.5rem;
  background:#fff; border:1px solid var(--sana-line); }
.sana-day-name { font-weight:700; font-size:.9rem; }
.sana-day-date { color:var(--sana-muted); font-size:.78rem; }
.sana-day-today { background:var(--sana-primary); border-color:var(--sana-primary); }
.sana-day-today .sana-day-name, .sana-day-today .sana-day-date { color:#fff; }
.sana-day-past { opacity:.45; }
.sana-day-empty { color:var(--sana-muted); font-size:.78rem; text-align:center; padding:.6rem 0; }
.sana-slot { background:#fff; border:1px solid var(--sana-line); border-left:4px solid var(--sana-primary);
  border-radius:.6rem; padding:.45rem .55rem; margin-bottom:.25rem; font-size:.78rem; line-height:1.3; }
.sana-slot-time { font-weight:700; color:var(--sana-ink); }
.sana-slot-name { font-weight:600; margin:.1rem 0; }
.sana-slot-meta { color:var(--sana-muted); }
.sana-slot-status { margin-top:.2rem; font-weight:600; color:var(--sana-primary); }
.sana-slot-low { border-left-color:#B9861A; } .sana-slot-low .sana-slot-status { color:#7A5A0E; }
.sana-slot-full { opacity:.55; border-left-color:#9AA19F; } .sana-slot-full .sana-slot-status { color:var(--sana-muted); }
.sana-slot-booked { background:#EEF6F3; border-left-color:#1F5C50; }
.sana-class-top { display:flex; justify-content:space-between; align-items:center; }
.sana-class-emoji { font-size:1.6rem; }
.sana-class-name { font-weight:700; font-size:1.05rem; margin-top:.35rem; color:var(--sana-ink); }
.sana-class-when { color:var(--sana-primary); font-weight:600; font-size:.88rem; margin-top:.15rem; }
.sana-class-meta { color:var(--sana-muted); font-size:.82rem; margin-top:.2rem; text-transform:capitalize; }
.sana-spots { font-size:.75rem; padding:.12rem .5rem; border-radius:99px; }
.sana-spots-ok { background:#E3F1ED; color:#1F5C50; }
.sana-spots-low { background:#FDF3DC; color:#7A5A0E; }

/* wrapped */
.wr-slide { border-radius:1.6rem; padding:2.6rem 2.8rem; min-height:380px; color:#fff; position:relative;
  overflow:hidden; display:flex; flex-direction:column; justify-content:center; }
.wr-slide::after { content:""; position:absolute; right:-80px; top:-80px; width:300px; height:300px;
  border-radius:50%; background:rgba(255,255,255,.12); }
.wr-intro { background:linear-gradient(135deg,#1F6656,#3E9A86 55%,#F4A261); }
.wr-move { background:linear-gradient(135deg,#C2410C,#F97316 60%,#FBBF24); }
.wr-food { background:linear-gradient(135deg,#166534,#22A06B 60%,#A3E635); }
.wr-rest { background:linear-gradient(135deg,#1E1B4B,#4338CA 60%,#818CF8); }
.wr-chat { background:linear-gradient(135deg,#831843,#DB2777 60%,#F9A8D4); }
.wr-persona { background:linear-gradient(135deg,#111827,#1F6656 60%,#F4A261); }
.wr-kicker { text-transform:uppercase; letter-spacing:.14em; font-size:.8rem; font-weight:700; opacity:.85; }
.wr-big { font-size:3.2rem; font-weight:900; line-height:1.05; margin:.5rem 0 .7rem; letter-spacing:-.03em; }
.wr-line { font-size:1.1rem; max-width:44rem; opacity:.95; }
.wr-facts { display:flex; flex-wrap:wrap; gap:.8rem; margin-top:1.6rem; position:relative; z-index:1; }
.wr-fact { background:rgba(255,255,255,.16); border-radius:1rem; padding:.7rem 1rem; min-width:9rem; }
.wr-fact-v { font-size:1.15rem; font-weight:800; }
.wr-fact-k { font-size:.75rem; opacity:.85; text-transform:uppercase; letter-spacing:.06em; }
.wr-nudge { margin-top:1.6rem; background:rgba(255,255,255,.14); border-radius:1rem; padding:.8rem 1rem;
  max-width:44rem; position:relative; z-index:1; }
.wr-dots { text-align:center; letter-spacing:.35rem; color:#C9C2B6; font-size:1.1rem; }
.wr-dots b { color:var(--sana-primary); }

/* tabs */
[data-baseweb="tab-list"] { gap:.4rem; }
[data-baseweb="tab"] { padding:.4rem .9rem; border-radius:99px; }
</style>
"""
