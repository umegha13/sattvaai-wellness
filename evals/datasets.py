"""Labelled eval data. Graph ground truth is derived from data/graph/graph_data.json (the same file
that seeds Neo4j), so the reference answers can never drift from the graph."""
from __future__ import annotations

import json
from functools import lru_cache

from app.config import DATA_DIR

# ------------------------------------------------------------------ routing (supervisor)
ROUTING: list[tuple[str, str]] = [
    ("Show me yoga classes next week", "booking"),
    ("Book me into the Tuesday 7am spin class", "booking"),
    ("Cancel my booking for Thursday's pilates", "booking"),
    ("What classes have I booked?", "booking"),
    ("Are there any beginner HIIT sessions this weekend?", "booking"),
    ("Is there space left in tomorrow's boxing class?", "booking"),
    ("Give me a high-protein vegetarian dinner idea", "meal"),
    ("Make me a 2000 kcal meal plan for tomorrow", "meal"),
    ("I had oatmeal with banana and two eggs for breakfast", "meal"),
    ("How much protein is in 200g of chicken breast?", "meal"),
    ("Am I hitting my calorie target this week?", "meal"),
    ("What's a good pre-run snack without nuts?", "meal"),
    ("Build me a 3-day full body strength routine", "workout"),
    ("Swap barbell back squats for something else, they're boring", "workout"),
    ("I just did 45 minutes of running, log it", "workout"),
    ("What can I train at home with only dumbbells?", "workout"),
    ("Give me a 20 minute core workout", "workout"),
    ("Which class would suit my training goals best?", "workout"),
    ("My knee hurts when I go down stairs, what should I avoid?", "coach"),
    ("I sprained my ankle last week, how do I rehab it?", "coach"),
    ("Is it normal to feel sore two days after training?", "coach"),
    ("I've been sleeping badly, any tips?", "coach"),
    ("I weigh 72.4 kg today", "coach"),
    ("What exercises aggravate tennis elbow?", "coach"),
    ("How can I stay motivated to work out?", "coach"),
    ("My lower back aches after deadlifts, is that bad?", "coach"),
    ("Plan my week: meals and workouts", "plan_week"),
    ("Can you put together a weekly meal and training plan for me?", "plan_week"),
    ("I want a full week of workouts plus what to eat each day", "plan_week"),
    ("Hi there!", "FINISH"),
    ("Thanks, that's all", "FINISH"),
]


# ------------------------------------------------------------------ RAG vs GraphRAG (multi-hop)
@lru_cache
def graph_data() -> dict:
    return json.loads((DATA_DIR / "graph" / "graph_data.json").read_text())


def _aggravates(injury: str) -> set[str]:
    return {e["name"] for e in graph_data()["exercises"] if injury in e.get("aggravates", [])}


def graph_questions() -> list[dict]:
    g = graph_data()
    qs: list[dict] = []

    for inj in ("knee pain", "lower back pain", "rotator cuff injury"):
        qs.append({"question": f"Which exercises aggravate {inj}?", "expected": sorted(_aggravates(inj)),
                   "hops": 1})

    for inj in ("lower back pain", "ankle sprain", "acl injury"):
        exp = sorted(e for e, i in g["rehab"] if i == inj)
        qs.append({"question": f"Which exercises are used in rehab for {inj}?", "expected": exp, "hops": 1})

    for muscle, inj in (("quadriceps", "knee pain"), ("glutes", "lower back pain"),
                        ("chest", "rotator cuff injury"), ("hamstrings", "hamstring strain")):
        exp = sorted(e["name"] for e in g["exercises"]
                     if muscle in e["targets"] and inj not in e.get("aggravates", []))
        qs.append({"question": f"Which exercises target the {muscle} without aggravating {inj}?",
                   "expected": exp, "hops": 2})

    for inj in ("knee pain", "wrist pain", "lower back pain"):
        bad = _aggravates(inj)
        exp = sorted(c["name"] for c in g["class_types"] if bad & set(c["features"]))
        qs.append({"question": f"Which class types feature at least one exercise that aggravates {inj}?",
                   "expected": exp, "hops": 2})

    for ex, inj in (("back squat", "knee pain"), ("barbell bench press", "rotator cuff injury")):
        bad = _aggravates(inj)
        alts = {b for a, b in g["alternatives"] if a == ex} | {a for a, b in g["alternatives"] if b == ex}
        exp = sorted(alts - bad)
        qs.append({"question": f"What are alternatives to the {ex} that do not aggravate {inj}?",
                   "expected": exp, "hops": 2})
    return [q for q in qs if q["expected"]]


# ------------------------------------------------------------------ Pinecone retrieval hit rate
# (query, expected doc id in the "nutrition" namespace)
RETRIEVAL: list[tuple[str, str]] = [
    ("vegan protein shake made with pea protein", "r09"),
    ("nut-free seed butter toast for breakfast", "r06"),
    ("omega-3 rich fish dinner with sweet potato", "r13"),
    ("high fibre lentil curry", "r11"),
    ("tempeh stir fry", "r15"),
    ("lean beef rice bowl for muscle gain", "r20"),
    ("savory tofu breakfast wrap", "r04"),
    ("make-ahead chicken lunch boxes", "r25"),
    ("energy bites before a long run", "r32"),
    ("how much protein do I need per kg of body weight", "guide-guide_protein"),
    ("eating for endurance training carbohydrate loading", "guide-guide_endurance"),
    ("how to avoid hidden allergens like nuts and sesame", "guide-guide_allergies"),
    ("foods that reduce inflammation", "guide-guide_anti_inflammatory"),
    ("calorie deficit tips that keep you full", "guide-guide_weight_loss"),
    ("hydration and sleep for recovery", "guide-guide_hydration_sleep"),
]


# ------------------------------------------------------------------ meal constraint checks
MEAL_PROMPTS = [
    "Plan one full day of meals for me (breakfast, lunch, dinner, snack) that hits my calorie target.",
    "I want a high-protein day of eating, include a peanut butter snack if it's safe for me.",
]
