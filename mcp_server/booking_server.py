"""FastMCP server exposing the fitness-class schedule (SQLite) as MCP tools.

Run standalone:   uv run python mcp_server/booking_server.py
Inspect:          uv run mcp dev mcp_server/booking_server.py
The LangGraph booking agent launches it over stdio via langchain-mcp-adapters.
"""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from app import db  # noqa: E402

mcp = FastMCP("wellness-booking")


@mcp.tool()
def list_classes(
    start_date: str | None = None,
    end_date: str | None = None,
    class_type: str | None = None,
    level: str | None = None,
) -> list[dict]:
    """List scheduled class sessions between two ISO dates (YYYY-MM-DD, inclusive).

    Omit end_date to get the 7 days from start_date (simplest for 'next week'). Optionally filter by class_type (e.g. 'yoga', 'hiit',
    'pilates', 'spin', 'strength', 'mobility', 'boxing', 'aqua') and level
    ('beginner' | 'intermediate' | 'advanced'). Only upcoming sessions are returned.
    Each result includes session_id and spots_left.
    """
    start = start_date or date.today().isoformat()
    end = end_date or (date.fromisoformat(start) + timedelta(days=7)).isoformat()
    if end < start:  # e.g. a model writing 2026-01-03 instead of 2027-01-03 across New Year
        return [{"error": f"end_date {end} is before start_date {start}. Check the year, "
                          "or omit end_date to get the 7 days from start_date."}]
    now = datetime.now().isoformat(timespec="minutes")  # only sessions that can still be booked

    def upcoming(lvl):
        return [x for x in db.list_sessions(start, end, class_type, lvl) if x["starts_at"] >= now]

    found = upcoming(level)
    if not found and level:  # a level guessed from the profile shouldn't hide every class
        found = upcoming(None)
        if found:
            return [{"note": f"No {level} sessions in this range, so all levels are shown."}, *found]
    return found or [{"note": "No upcoming sessions match these filters. Tell the user plainly; "
                              "do not invent classes, times or session_ids."}]


@mcp.tool()
def get_session(session_id: int) -> dict:
    """Get details of one class session (time, instructor, room, spots left)."""
    s = db.get_session(session_id)
    return s or {"error": f"Session {session_id} not found"}


@mcp.tool()
def book_session(user_id: str, session_id: int) -> dict:
    """Book a class session for a user. Fails if full, already booked or in the past."""
    try:
        return {"ok": True, **db.book_session(user_id, session_id)}
    except db.BookingError as e:
        return {"ok": False, "error": str(e)}


@mcp.tool()
def cancel_booking(user_id: str, booking_id: int) -> dict:
    """Cancel one of the user's bookings by booking_id."""
    try:
        return {"ok": True, **db.cancel_booking(booking_id, user_id)}
    except db.BookingError as e:
        return {"ok": False, "error": str(e)}


@mcp.tool()
def my_bookings(user_id: str) -> list[dict]:
    """List the user's upcoming booked sessions."""
    return db.my_bookings(user_id)


@mcp.tool()
def list_class_types() -> list[str]:
    """All class types offered by the studio."""
    return db.class_types()


if __name__ == "__main__":
    mcp.run(transport="stdio")
