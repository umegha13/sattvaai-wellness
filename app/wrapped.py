"""Sattva Wrapped: a year-end recap built from the person's own logs, bookings and chats.

Plain rules over SQLite (plus the chat log), no LLM calls, so it is instant, free and repeatable.
Every number states the window it covers: the demo personas only have a few weeks of data.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

from app import db

# Wellness persona by favourite activity (fun label + one line).
PERSONAS = {
    "running":  ("The Steady Strider", "You kept showing up, one kilometre at a time."),
    "strength": ("The Iron Builder", "Rep by rep, you built something solid."),
    "yoga":     ("The Mindful Mover", "Breath first, then movement. Balance suits you."),
    "pilates":  ("The Core Crafter", "Small, precise moves, big results."),
    "walking":  ("The Daily Wanderer", "You proved every step counts."),
    "aqua":     ("The Water Spirit", "Low impact, high spirit."),
    "mobility": ("The Smooth Operator", "You looked after your joints like a pro."),
    "spin":     ("The Pedal Pusher", "Wheels turning, energy rising."),
    "hiit":     ("The Spark", "Short bursts, big energy."),
}
DEFAULT_PERSONA = ("The Fresh Starter", "Every journey starts with a first step, and you've taken it.")

AGENT_LABELS = {"booking": "Classes", "meal": "Nutrition", "workout": "Training", "coach": "Recovery",
                "plan_week": "Weekly plan"}


def _chat_stats(user_id: str, log_path: Path | None) -> dict[str, Any]:
    from app.tracelog import LOG

    path = log_path or LOG
    questions, routes = 0, Counter()
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("user") != user_id:
                continue
            if ev.get("type") == "question":
                questions += 1
            elif ev.get("type") == "route" and ev.get("next") in AGENT_LABELS:
                routes[ev["next"]] += 1
    top = routes.most_common(1)
    return {"questions": questions,
            "top_specialist": AGENT_LABELS[top[0][0]] if top else None,
            "specialists_used": len(routes)}


def compute(user_id: str, year: int | None = None, db_path=None, log_path: Path | None = None) -> dict[str, Any]:
    year = year or date.today().year
    start, end = f"{year}-01-01", f"{year}-12-31"
    prof = db.get_profile(user_id, db_path)
    with db.connect(db_path) as c:
        q = lambda sql: db._rows(c.execute(sql, (user_id, start, end)))  # noqa: E731
        meals = q("SELECT logged_at, description, kcal, protein_g FROM meal_logs"
                  " WHERE user_id = ? AND date(logged_at) BETWEEN ? AND ? ORDER BY logged_at")
        workouts = q("SELECT logged_at, workout_type, minutes FROM workout_logs"
                     " WHERE user_id = ? AND date(logged_at) BETWEEN ? AND ? ORDER BY logged_at")
        metrics = q("SELECT date(logged_at) AS day, kind, AVG(value) AS value FROM metrics"
                    " WHERE user_id = ? AND date(logged_at) BETWEEN ? AND ? GROUP BY day, kind ORDER BY day")
        classes = q("SELECT c.name, c.class_type, c.instructor, s.starts_at FROM bookings b"
                    " JOIN sessions s ON s.id = b.session_id JOIN classes c ON c.id = s.class_id"
                    " WHERE b.user_id = ? AND b.status = 'booked' AND date(s.starts_at) BETWEEN ? AND ?")

    days = sorted({r["logged_at"][:10] for r in meals + workouts} | {r["day"] for r in metrics})
    name = next((u["name"] for u in db.list_users(db_path) if u["user_id"] == user_id), user_id)
    out: dict[str, Any] = {
        "year": year, "name": name, "first_day": days[0] if days else None, "last_day": days[-1] if days else None,
        "active_days": len(days), "has_data": bool(days)}

    # --- movement
    minutes = sum(w["minutes"] for w in workouts)
    by_type = Counter()
    for w in workouts:
        by_type[w["workout_type"]] += w["minutes"]
    weekdays = Counter(datetime.fromisoformat(w["logged_at"]).strftime("%A") for w in workouts)
    fav = by_type.most_common(1)[0][0] if by_type else None
    out["move"] = {
        "workouts": len(workouts), "minutes": minutes,
        "favourite": fav, "favourite_share": round(100 * by_type[fav] / minutes) if fav and minutes else 0,
        "types": [t for t, _ in by_type.most_common()],
        "longest": max((w["minutes"] for w in workouts), default=0),
        "best_weekday": weekdays.most_common(1)[0][0] if weekdays else None,
    }

    # --- food
    per_day: dict[str, dict[str, float]] = {}
    for m in meals:
        d = per_day.setdefault(m["logged_at"][:10], {"kcal": 0.0, "protein_g": 0.0})
        d["kcal"] += m["kcal"] or 0
        d["protein_g"] += m["protein_g"] or 0
    pt = prof.get("daily_protein_target_g") or 0
    top_protein = max(meals, key=lambda m: m["protein_g"] or 0, default=None)
    out["food"] = {
        "meals": len(meals), "days_logged": len(per_day),
        "avg_kcal": round(sum(d["kcal"] for d in per_day.values()) / len(per_day)) if per_day else 0,
        "kcal_target": prof.get("daily_kcal_target") or 0,
        "protein_g": round(sum(d["protein_g"] for d in per_day.values())),
        "protein_days_hit": sum(1 for d in per_day.values() if pt and d["protein_g"] >= pt),
        "top_meal": Counter(m["description"] for m in meals).most_common(1)[0][0] if meals else None,
        "top_protein_meal": top_protein["description"] if top_protein else None,
        "top_protein_g": round(top_protein["protein_g"] or 0) if top_protein else 0,
    }

    # --- rest and body
    sleep = [r for r in metrics if r["kind"] == "sleep_h"]
    weight = [r for r in metrics if r["kind"] == "weight_kg"]
    best = max(sleep, key=lambda r: r["value"], default=None)
    out["rest"] = {
        "nights": len(sleep),
        "avg_sleep": round(sum(r["value"] for r in sleep) / len(sleep), 1) if sleep else None,
        "nights_7h": sum(1 for r in sleep if r["value"] >= 7),
        "best_night": round(best["value"], 1) if best else None,
        "best_night_day": best["day"] if best else None,
        "weight_change": round(weight[-1]["value"] - weight[0]["value"], 1) if len(weight) > 1 else None,
    }

    # --- classes and chats
    out["classes"] = {"booked": len(classes),
                      "favourite": Counter(c["class_type"] for c in classes).most_common(1)[0][0] if classes else None,
                      "instructor": Counter(c["instructor"] for c in classes).most_common(1)[0][0] if classes else None}
    out["chat"] = _chat_stats(user_id, log_path)

    # --- persona and a nudge for next year (the weakest area)
    out["persona"] = PERSONAS.get(fav or "", DEFAULT_PERSONA)
    r, f = out["rest"], out["food"]
    if r["avg_sleep"] is not None and r["avg_sleep"] < 7:
        nudge = f"Protect your sleep: you averaged {r['avg_sleep']} h. Aim for 7+ on most nights."
    elif f["days_logged"] and f["protein_days_hit"] < f["days_logged"] / 2:
        nudge = f"Make protein easy: you hit your {pt:g} g target on {f['protein_days_hit']} of {f['days_logged']} days."
    elif out["move"]["workouts"] < 8:
        nudge = "Book one class a week. Showing up is the habit that makes the rest stick."
    else:
        nudge = "Try something new: add a class type you haven't done yet to your week."
    out["nudge"] = nudge
    return out
