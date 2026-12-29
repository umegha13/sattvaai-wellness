"""Create wellness.db: weekly class template, 4 weeks of sessions, 3 demo personas with 3 weeks of logs.

    uv run python scripts/seed_sqlite.py [--reset]
"""
from __future__ import annotations

import argparse
import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db  # noqa: E402
from app.config import settings  # noqa: E402
from app.nutrition import calc, recipes  # noqa: E402

# (name, class_type, instructor, room, capacity, level, duration, weekday, start)
CLASS_TEMPLATE = [
    ("Sunrise Vinyasa Yoga", "yoga", "Asha", "Studio A", 18, "all", 60, 0, "07:00"),
    ("Power HIIT", "hiit", "Diego", "Studio B", 16, "intermediate", 45, 0, "18:00"),
    ("Rhythm Spin", "spin", "Mia", "Cycle Room", 20, "all", 45, 1, "06:30"),
    ("Mat Pilates", "pilates", "Claire", "Studio A", 14, "beginner", 50, 1, "12:15"),
    ("Barbell Strength", "strength", "Tom", "Weights Floor", 10, "intermediate", 60, 1, "18:30"),
    ("Mobility & Rehab", "mobility", "Asha", "Studio A", 12, "beginner", 45, 2, "08:00"),
    ("Boxing Conditioning", "boxing", "Diego", "Studio B", 14, "intermediate", 50, 2, "19:00"),
    ("Aqua Fit", "aqua", "Lena K", "Pool", 15, "beginner", 45, 3, "10:00"),
    ("Yin Yoga", "yoga", "Asha", "Studio A", 18, "beginner", 60, 3, "19:30"),
    ("Express HIIT", "hiit", "Mia", "Studio B", 16, "all", 30, 4, "07:00"),
    ("Strength Foundations", "strength", "Tom", "Weights Floor", 10, "beginner", 60, 4, "17:30"),
    ("Weekend Spin", "spin", "Mia", "Cycle Room", 20, "all", 45, 5, "09:00"),
    ("Pilates Core Burn", "pilates", "Claire", "Studio A", 14, "intermediate", 50, 5, "10:30"),
    ("Sunday Mobility Flow", "mobility", "Asha", "Studio A", 12, "all", 45, 6, "10:00"),
    ("Aqua Recovery", "aqua", "Lena K", "Pool", 15, "all", 40, 6, "11:30"),
]

PERSONAS = {
    "priya": ("Priya", {
        "goals": ["run a half marathon", "maintain weight"],
        "diet": "vegetarian",
        "food_allergies": ["peanuts", "tree nuts"],
        "drug_allergies": [],
        "current_injuries": [],
        "equipment": ["bodyweight", "mat", "resistance band", "dumbbells"],
        "fitness_level": "intermediate",
        "daily_kcal_target": 2100,
        "daily_protein_target_g": 95,
        "dislikes": ["mushrooms"],
    }),
    "marcus": ("Marcus", {
        "goals": ["build muscle", "squat pain-free again"],
        "diet": "omnivore",
        "food_allergies": [],
        "drug_allergies": [],
        "current_injuries": ["knee pain"],
        "equipment": ["barbell", "dumbbells", "bench", "cable machine", "box", "resistance band", "mat"],
        "fitness_level": "advanced",
        "daily_kcal_target": 2900,
        "daily_protein_target_g": 180,
        "dislikes": [],
    }),
    "lena": ("Lena", {
        "goals": ["lose 6 kg", "build a habit of 3 workouts a week"],
        "diet": "pescatarian",
        "food_allergies": ["dairy"],
        "drug_allergies": ["ibuprofen"],
        "current_injuries": ["lower back pain"],
        "equipment": ["bodyweight", "mat", "resistance band"],
        "fitness_level": "beginner",
        "daily_kcal_target": 1700,
        "daily_protein_target_g": 110,
        "dislikes": ["tofu"],
    }),
}

WORKOUT_HABITS = {
    "priya": [("running", 45), ("running", 70), ("yoga", 60), ("strength", 40)],
    "marcus": [("strength", 75), ("strength", 70), ("spin", 45), ("mobility", 30)],
    "lena": [("walking", 30), ("pilates", 50), ("aqua", 45)],
}
START_WEIGHT = {"priya": 58.0, "marcus": 84.0, "lena": 78.5}


def _safe_recipes(profile):
    from app.nutrition import normalise_allergies, DIET_ALLOWED_TAGS
    allergies = normalise_allergies(profile["food_allergies"])
    allowed = DIET_ALLOWED_TAGS.get(profile["diet"])
    out = []
    for r in recipes():
        if allergies & set(r["allergens"]):
            continue
        if allowed and not (set(r["diet"]) & allowed):
            continue
        if any(d in i["food"] for d in profile["dislikes"] for i in r["ingredients"]):
            continue
        out.append(r)
    return out


def seed_logs(user_id: str, profile: dict, days: int = 21, db_path=None) -> None:
    rng = random.Random(user_id)
    pool = _safe_recipes(profile)
    by_type = {t: [r for r in pool if r["meal_type"] == t] for t in ("breakfast", "lunch", "dinner", "snack")}
    weight = START_WEIGHT[user_id]
    trend = {"priya": 0.0, "marcus": 0.04, "lena": -0.06}[user_id]
    today = date.today()
    for i in range(days, 0, -1):
        d = today - timedelta(days=i)
        if rng.random() < 0.85:  # some days unlogged, like real life
            for meal_type, hour in (("breakfast", 8), ("lunch", 13), ("dinner", 19), ("snack", 16)):
                options = by_type.get(meal_type) or pool
                if meal_type == "snack" and rng.random() < 0.4:
                    continue
                r = rng.choice(options)
                scale = rng.uniform(1.3, 1.8) if user_id == "marcus" else rng.uniform(0.85, 1.15)
                items = [{"food": x["food"], "grams": round(x["grams"] * scale)} for x in r["ingredients"]]
                totals = calc(items)["totals"]
                db.log_meal(user_id, r["name"], items, totals,
                            logged_at=datetime(d.year, d.month, d.day, hour).isoformat(), db_path=db_path)
        habits = WORKOUT_HABITS[user_id]
        if rng.random() < len(habits) / 7:
            wtype, mins = rng.choice(habits)
            db.log_workout(user_id, wtype, mins + rng.randint(-10, 10),
                           logged_at=datetime(d.year, d.month, d.day, 18).isoformat(), db_path=db_path)
        weight += trend + rng.uniform(-0.25, 0.25)
        if i % 2 == 0:
            db.log_metric(user_id, "weight_kg", round(weight, 1),
                          logged_at=datetime(d.year, d.month, d.day, 7).isoformat(), db_path=db_path)
        db.log_metric(user_id, "sleep_h", round(rng.uniform(5.8, 8.4), 1),
                      logged_at=datetime(d.year, d.month, d.day, 7).isoformat(), db_path=db_path)


def seed(db_path=None, reset: bool = False, with_logs: bool = True) -> None:
    path = Path(db_path) if db_path else settings.wellness_db
    if reset and path.exists():
        path.unlink()
    with db.connect(path) as c:
        if not c.execute("SELECT COUNT(*) FROM classes").fetchone()[0]:
            c.executemany(
                "INSERT INTO classes(name, class_type, instructor, room, capacity, level, duration_min,"
                " weekday, start_time) VALUES (?,?,?,?,?,?,?,?,?)",
                CLASS_TEMPLATE,
            )
    n = db.generate_sessions(weeks=4, db_path=path)
    for uid, (name, prof) in PERSONAS.items():
        if any(u["user_id"] == uid for u in db.list_users(path)):
            continue  # keep profile edits made during demos; use --reset to start over
        db.upsert_user(uid, name, prof, db_path=path)
        if with_logs:
            seed_logs(uid, prof, db_path=path)
    print(f"Seeded {path}: {len(CLASS_TEMPLATE)} classes, {n} new sessions, users={list(PERSONAS)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete the db first")
    args = ap.parse_args()
    seed(reset=args.reset)
