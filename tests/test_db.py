from datetime import date, timedelta

import pytest

from app import db


def test_seed_creates_personas_and_schedule(seeded):
    users = {u["user_id"] for u in db.list_users()}
    assert users == {"priya", "marcus", "lena"}
    assert db.class_types()
    week = db.list_sessions(date.today().isoformat(), (date.today() + timedelta(days=6)).isoformat())
    assert len(week) >= 10
    assert all("spots_left" in s for s in week)


def test_seed_keeps_demo_edits(seeded):
    from scripts.seed_sqlite import seed

    db.update_profile("priya", {"dislikes": ["olives"]})
    seed(seeded, reset=False, with_logs=False)
    assert "olives" in db.get_profile("priya")["dislikes"]


def test_book_and_cancel(future_session):
    sid = future_session["session_id"]
    b = db.book_session("priya", sid)
    assert b["spots_left"] == future_session["spots_left"] - 1
    assert [x["booking_id"] for x in db.my_bookings("priya")] == [b["booking_id"]]
    db.cancel_booking(b["booking_id"], "priya")
    assert db.my_bookings("priya") == []
    with pytest.raises(db.BookingError):
        db.cancel_booking(b["booking_id"], "priya")


def test_duplicate_booking_rejected(future_session):
    db.book_session("priya", future_session["session_id"])
    with pytest.raises(db.BookingError, match="Already booked"):
        db.book_session("priya", future_session["session_id"])


def test_full_session_rejected(future_session):
    sid = future_session["session_id"]
    with db.connect() as c:
        c.execute("UPDATE classes SET capacity = 1 WHERE id = (SELECT class_id FROM sessions WHERE id = ?)", (sid,))
    db.book_session("priya", sid)
    with pytest.raises(db.BookingError, match="full"):
        db.book_session("marcus", sid)


def test_past_session_and_unknown_user_rejected(future_session):
    with db.connect() as c:
        c.execute("UPDATE sessions SET starts_at = '2000-01-01T09:00' WHERE id = ?", (future_session["session_id"],))
    with pytest.raises(db.BookingError, match="already started"):
        db.book_session("priya", future_session["session_id"])
    with pytest.raises(db.BookingError, match="Unknown user"):
        db.book_session("nobody", future_session["session_id"])


def test_cannot_cancel_someone_elses_booking(future_session):
    b = db.book_session("priya", future_session["session_id"])
    with pytest.raises(db.BookingError, match="another user"):
        db.cancel_booking(b["booking_id"], "marcus")


def test_profile_lists_are_unioned_and_removable(seeded):
    db.update_profile("lena", {"food_allergies": ["sesame"]})
    p = db.get_profile("lena")
    assert {"dairy", "sesame"} <= set(p["food_allergies"])
    db.remove_from_profile("lena", "food_allergies", "sesame")
    assert "sesame" not in db.get_profile("lena")["food_allergies"]


def test_tracking_and_progress(seeded):
    before = db.progress_summary("marcus", 7)
    db.log_workout("marcus", "strength", 50, "legs")
    db.log_metric("marcus", "sleep_h", 7.5)
    after = db.progress_summary("marcus", 7)
    assert after["workouts"] == before["workouts"] + 1
    assert after["kcal_target"] == 2900
    with pytest.raises(ValueError):
        db.log_metric("marcus", "bogus", 1)
