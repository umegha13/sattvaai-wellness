"""Every test runs against a fresh temp SQLite DB (never data/wellness.db).

WELLNESS_DB is set before app.config is imported, so settings, the db module and the MCP
child process (which gets WELLNESS_DB passed explicitly) all point at the temp file.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="wellness-tests-"))
os.environ["WELLNESS_DB"] = str(_TMP / "wellness.db")
os.environ["CHECKPOINT_DB"] = str(_TMP / "checkpoints.db")
os.environ["LANGSMITH_TRACING"] = "false"

import pytest  # noqa: E402

from app.config import settings  # noqa: E402


@pytest.fixture
def seeded():
    """Fresh seeded DB (classes, 4 weeks of sessions, 3 personas, 21 days of logs)."""
    from scripts.seed_sqlite import seed

    seed(settings.wellness_db, reset=True, with_logs=True)
    return settings.wellness_db


@pytest.fixture
def future_session(seeded):
    from datetime import date, timedelta

    from app import db

    s = db.list_sessions((date.today() + timedelta(days=1)).isoformat(),
                         (date.today() + timedelta(days=14)).isoformat())
    return s[0]
