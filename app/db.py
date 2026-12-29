"""SQLite layer: class schedule, bookings, user profiles and tracking logs.

Shared by the MCP booking server, the LangChain tools and the Streamlit UI.
Every function takes an optional ``db_path`` so tests can use a temp file.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS profiles (
    user_id TEXT PRIMARY KEY REFERENCES users(id),
    data TEXT NOT NULL            -- JSON: goals, diet, allergies, injuries, equipment, ...
);
CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    class_type TEXT NOT NULL,     -- matches :ClassType {name} in Neo4j
    instructor TEXT NOT NULL,
    room TEXT NOT NULL,
    capacity INTEGER NOT NULL,
    level TEXT NOT NULL,          -- beginner | intermediate | advanced | all
    duration_min INTEGER NOT NULL,
    weekday INTEGER NOT NULL,     -- 0 = Monday
    start_time TEXT NOT NULL      -- HH:MM
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    class_id INTEGER NOT NULL REFERENCES classes(id),
    starts_at TEXT NOT NULL,      -- ISO datetime
    UNIQUE(class_id, starts_at)
);
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    status TEXT NOT NULL DEFAULT 'booked',   -- booked | cancelled
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meal_logs (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    logged_at TEXT NOT NULL,
    description TEXT NOT NULL,
    items TEXT NOT NULL,          -- JSON list of {food, grams}
    kcal REAL, protein_g REAL, carbs_g REAL, fat_g REAL
);
CREATE TABLE IF NOT EXISTS workout_logs (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    logged_at TEXT NOT NULL,
    workout_type TEXT NOT NULL,
    minutes INTEGER NOT NULL,
    notes TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    logged_at TEXT NOT NULL,
    kind TEXT NOT NULL,           -- weight_kg | sleep_h | mood_1_5 | water_l
    value REAL NOT NULL
);
"""

DEFAULT_PROFILE: dict[str, Any] = {
    "goals": [],
    "diet": "omnivore",
    "food_allergies": [],
    "drug_allergies": [],
    "current_injuries": [],
    "equipment": [],
    "fitness_level": "beginner",
    "daily_kcal_target": 2000,
    "daily_protein_target_g": 100,
    "dislikes": [],
}


def _path(db_path: Path | str | None) -> Path:
    return Path(db_path) if db_path else settings.wellness_db


@contextmanager
def connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    path = _path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def _rows(cur: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()]


# ---------------------------------------------------------------- schedule
def generate_sessions(weeks: int = 4, start: date | None = None, db_path=None) -> int:
    """Materialise dated sessions from the weekly class template."""
    start = start or date.today()
    monday = start - timedelta(days=start.weekday())
    n = 0
    with connect(db_path) as c:
        classes = _rows(c.execute("SELECT id, weekday, start_time FROM classes"))
        for w in range(weeks):
            for cl in classes:
                day = monday + timedelta(weeks=w, days=cl["weekday"])
                if day < start:
                    continue
                starts_at = f"{day.isoformat()}T{cl['start_time']}"
                cur = c.execute(
                    "INSERT OR IGNORE INTO sessions(class_id, starts_at) VALUES (?, ?)",
                    (cl["id"], starts_at),
                )
                n += cur.rowcount
    return n


_SESSION_SELECT = """
SELECT s.id AS session_id, s.starts_at, c.name, c.class_type, c.instructor, c.room,
       c.level, c.duration_min, c.capacity,
       c.capacity - (SELECT COUNT(*) FROM bookings b
                     WHERE b.session_id = s.id AND b.status = 'booked') AS spots_left
FROM sessions s JOIN classes c ON c.id = s.class_id
"""


def list_sessions(
    start_date: str,
    end_date: str,
    class_type: str | None = None,
    level: str | None = None,
    db_path=None,
) -> list[dict[str, Any]]:
    sql = _SESSION_SELECT + " WHERE date(s.starts_at) BETWEEN date(?) AND date(?)"
    args: list[Any] = [start_date, end_date]
    if class_type:
        sql += " AND (lower(c.class_type) = lower(?) OR lower(c.name) LIKE lower(?))"
        args += [class_type, f"%{class_type}%"]
    if level:
        sql += " AND (c.level = lower(?) OR c.level = 'all')"
        args.append(level)
    sql += " ORDER BY s.starts_at"
    with connect(db_path) as c:
        return _rows(c.execute(sql, args))


def get_session(session_id: int, db_path=None) -> dict[str, Any] | None:
    with connect(db_path) as c:
        rows = _rows(c.execute(_SESSION_SELECT + " WHERE s.id = ?", (session_id,)))
    return rows[0] if rows else None


class BookingError(ValueError):
    pass


def book_session(user_id: str, session_id: int, db_path=None) -> dict[str, Any]:
    with connect(db_path) as c:
        if not c.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone():
            raise BookingError(f"Unknown user '{user_id}'.")
        sess = _rows(c.execute(_SESSION_SELECT + " WHERE s.id = ?", (session_id,)))
        if not sess:
            raise BookingError(f"Session {session_id} does not exist.")
        sess = sess[0]
        if sess["starts_at"] < datetime.now().isoformat(timespec="minutes"):
            raise BookingError("That session has already started.")
        dup = c.execute(
            "SELECT id FROM bookings WHERE user_id = ? AND session_id = ? AND status = 'booked'",
            (user_id, session_id),
        ).fetchone()
        if dup:
            raise BookingError(f"Already booked (booking {dup['id']}).")
        if sess["spots_left"] <= 0:
            raise BookingError(f"'{sess['name']}' at {sess['starts_at']} is full.")
        cur = c.execute(
            "INSERT INTO bookings(user_id, session_id, created_at) VALUES (?, ?, ?)",
            (user_id, session_id, datetime.now().isoformat(timespec="seconds")),
        )
        return {"booking_id": cur.lastrowid, **sess, "spots_left": sess["spots_left"] - 1}


def cancel_booking(booking_id: int, user_id: str | None = None, db_path=None) -> dict[str, Any]:
    with connect(db_path) as c:
        row = c.execute("SELECT * FROM bookings WHERE id = ?", (booking_id,)).fetchone()
        if not row or row["status"] != "booked":
            raise BookingError(f"No active booking {booking_id}.")
        if user_id and row["user_id"] != user_id:
            raise BookingError("That booking belongs to another user.")
        c.execute("UPDATE bookings SET status = 'cancelled' WHERE id = ?", (booking_id,))
        return {"booking_id": booking_id, "status": "cancelled"}


def my_bookings(user_id: str, include_past: bool = False, db_path=None) -> list[dict[str, Any]]:
    sql = (
        "SELECT b.id AS booking_id, s.id AS session_id, s.starts_at, c.name, c.class_type, "
        "c.instructor, c.room FROM bookings b JOIN sessions s ON s.id = b.session_id "
        "JOIN classes c ON c.id = s.class_id WHERE b.user_id = ? AND b.status = 'booked'"
    )
    args: list[Any] = [user_id]
    if not include_past:
        sql += " AND s.starts_at >= ?"
        args.append(datetime.now().isoformat(timespec="minutes"))
    with connect(db_path) as c:
        return _rows(c.execute(sql + " ORDER BY s.starts_at", args))


def class_types(db_path=None) -> list[str]:
    with connect(db_path) as c:
        return [r[0] for r in c.execute("SELECT DISTINCT class_type FROM classes ORDER BY 1")]


# ---------------------------------------------------------------- users / profiles
def upsert_user(user_id: str, name: str, profile: dict[str, Any] | None = None, db_path=None) -> None:
    with connect(db_path) as c:
        c.execute("INSERT OR REPLACE INTO users(id, name) VALUES (?, ?)", (user_id, name))
        data = {**DEFAULT_PROFILE, **(profile or {})}
        c.execute(
            "INSERT OR REPLACE INTO profiles(user_id, data) VALUES (?, ?)", (user_id, json.dumps(data))
        )


def list_users(db_path=None) -> list[dict[str, Any]]:
    with connect(db_path) as c:
        return _rows(c.execute("SELECT id AS user_id, name FROM users ORDER BY name"))


def get_profile(user_id: str, db_path=None) -> dict[str, Any]:
    with connect(db_path) as c:
        row = c.execute("SELECT data FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
    return {**DEFAULT_PROFILE, **(json.loads(row["data"]) if row else {})}


LIST_FIELDS = {"goals", "food_allergies", "drug_allergies", "current_injuries", "equipment", "dislikes"}


def update_profile(user_id: str, changes: dict[str, Any], merge_lists: bool = True, db_path=None) -> dict[str, Any]:
    """Apply changes. List fields are unioned when merge_lists=True (safe default for allergies)."""
    prof = get_profile(user_id, db_path)
    for k, v in changes.items():
        if k not in DEFAULT_PROFILE or v is None:
            continue
        if k in LIST_FIELDS and merge_lists:
            vals = v if isinstance(v, list) else [v]
            existing = {x.lower() for x in prof[k]}
            prof[k] = prof[k] + [x for x in vals if x and x.lower() not in existing]
        else:
            prof[k] = v
    with connect(db_path) as c:
        c.execute(
            "INSERT OR REPLACE INTO profiles(user_id, data) VALUES (?, ?)", (user_id, json.dumps(prof))
        )
    return prof


def remove_from_profile(user_id: str, field: str, value: str, db_path=None) -> dict[str, Any]:
    prof = get_profile(user_id, db_path)
    if field in LIST_FIELDS:
        prof[field] = [x for x in prof[field] if x.lower() != value.lower()]
        with connect(db_path) as c:
            c.execute("UPDATE profiles SET data = ? WHERE user_id = ?", (json.dumps(prof), user_id))
    return prof


# ---------------------------------------------------------------- tracking
def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def log_meal(user_id, description, items, totals, logged_at=None, db_path=None) -> int:
    with connect(db_path) as c:
        cur = c.execute(
            "INSERT INTO meal_logs(user_id, logged_at, description, items, kcal, protein_g, carbs_g, fat_g)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (user_id, logged_at or _now(), description, json.dumps(items),
             totals.get("kcal"), totals.get("protein_g"), totals.get("carbs_g"), totals.get("fat_g")),
        )
        return cur.lastrowid


def log_workout(user_id, workout_type, minutes, notes="", logged_at=None, db_path=None) -> int:
    with connect(db_path) as c:
        cur = c.execute(
            "INSERT INTO workout_logs(user_id, logged_at, workout_type, minutes, notes) VALUES (?,?,?,?,?)",
            (user_id, logged_at or _now(), workout_type, int(minutes), notes),
        )
        return cur.lastrowid


METRIC_KINDS = {"weight_kg", "sleep_h", "mood_1_5", "water_l"}


def log_metric(user_id, kind, value, logged_at=None, db_path=None) -> int:
    if kind not in METRIC_KINDS:
        raise ValueError(f"kind must be one of {sorted(METRIC_KINDS)}")
    with connect(db_path) as c:
        cur = c.execute(
            "INSERT INTO metrics(user_id, logged_at, kind, value) VALUES (?,?,?,?)",
            (user_id, logged_at or _now(), kind, float(value)),
        )
        return cur.lastrowid


def daily_nutrition(user_id: str, days: int = 14, db_path=None) -> list[dict[str, Any]]:
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    with connect(db_path) as c:
        return _rows(c.execute(
            "SELECT date(logged_at) AS day, ROUND(SUM(kcal)) AS kcal, ROUND(SUM(protein_g)) AS protein_g,"
            " ROUND(SUM(carbs_g)) AS carbs_g, ROUND(SUM(fat_g)) AS fat_g FROM meal_logs"
            " WHERE user_id = ? AND date(logged_at) >= ? GROUP BY day ORDER BY day",
            (user_id, since),
        ))


def workouts(user_id: str, days: int = 28, db_path=None) -> list[dict[str, Any]]:
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    with connect(db_path) as c:
        return _rows(c.execute(
            "SELECT date(logged_at) AS day, workout_type, minutes, notes FROM workout_logs"
            " WHERE user_id = ? AND date(logged_at) >= ? ORDER BY logged_at",
            (user_id, since),
        ))


def meal_entries(user_id: str, days: int = 14, db_path=None) -> list[dict[str, Any]]:
    """Each logged meal, newest first."""
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    with connect(db_path) as c:
        rows = _rows(c.execute(
            "SELECT logged_at, description, items, kcal, protein_g, carbs_g, fat_g FROM meal_logs"
            " WHERE user_id = ? AND date(logged_at) >= ? ORDER BY logged_at DESC",
            (user_id, since),
        ))
    for r in rows:
        r["items"] = json.loads(r["items"] or "[]")
    return rows


def daily_metrics(user_id: str, days: int = 28, db_path=None) -> list[dict[str, Any]]:
    """One row per day with the average of each metric kind logged that day (weight, sleep, mood, water)."""
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    with connect(db_path) as c:
        rows = _rows(c.execute(
            "SELECT date(logged_at) AS day, kind, AVG(value) AS value FROM metrics"
            " WHERE user_id = ? AND date(logged_at) >= ? GROUP BY day, kind ORDER BY day DESC",
            (user_id, since),
        ))
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        out.setdefault(r["day"], {"day": r["day"]})[r["kind"]] = r["value"]
    return list(out.values())


def metric_series(user_id: str, kind: str, days: int = 28, db_path=None) -> list[dict[str, Any]]:
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    with connect(db_path) as c:
        return _rows(c.execute(
            "SELECT date(logged_at) AS day, AVG(value) AS value FROM metrics"
            " WHERE user_id = ? AND kind = ? AND date(logged_at) >= ? GROUP BY day ORDER BY day",
            (user_id, kind, since),
        ))


def progress_summary(user_id: str, days: int = 7, db_path=None) -> dict[str, Any]:
    prof = get_profile(user_id, db_path)
    nut = daily_nutrition(user_id, days, db_path)
    wk = workouts(user_id, days, db_path)
    weight = metric_series(user_id, "weight_kg", 60, db_path)
    sleep = metric_series(user_id, "sleep_h", days, db_path)
    logged_days = len(nut)
    avg_kcal = round(sum(d["kcal"] or 0 for d in nut) / logged_days) if logged_days else None
    avg_protein = round(sum(d["protein_g"] or 0 for d in nut) / logged_days) if logged_days else None
    return {
        "period_days": days,
        "days_with_meal_logs": logged_days,
        "avg_daily_kcal": avg_kcal,
        "kcal_target": prof["daily_kcal_target"],
        "avg_kcal_vs_target": (avg_kcal - prof["daily_kcal_target"]) if avg_kcal is not None else None,
        "avg_daily_protein_g": avg_protein,
        "protein_target_g": prof["daily_protein_target_g"],
        "workouts": len(wk),
        "workout_minutes": sum(w["minutes"] for w in wk),
        "workout_types": sorted({w["workout_type"] for w in wk}),
        "weight_start_kg": weight[0]["value"] if weight else None,
        "weight_latest_kg": weight[-1]["value"] if weight else None,
        "avg_sleep_h": round(sum(s["value"] for s in sleep) / len(sleep), 1) if sleep else None,
    }
