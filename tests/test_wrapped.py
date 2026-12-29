"""Sattva Wrapped is computed straight from the seeded logs."""
from app import db, wrapped


def test_wrapped_counts_match_the_logs(seeded, tmp_path):
    w = wrapped.compute("marcus", log_path=tmp_path / "none.jsonl")
    assert w["has_data"]
    rows = db.workouts("marcus", 400)
    assert w["move"]["workouts"] == len(rows)
    assert w["move"]["minutes"] == sum(r["minutes"] for r in rows)
    assert w["move"]["favourite"] == "strength"
    assert w["persona"][0] == "The Iron Builder"
    assert w["chat"]["questions"] == 0  # empty chat log
    assert w["nudge"]


def test_wrapped_for_someone_new_has_no_data(seeded, tmp_path):
    db.upsert_user("fresh", "Fresh Start", {})
    w = wrapped.compute("fresh", log_path=tmp_path / "none.jsonl")
    assert not w["has_data"] and w["persona"] == wrapped.DEFAULT_PERSONA
