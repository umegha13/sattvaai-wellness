"""Booking tools come from the FastMCP server (stdio) via langchain-mcp-adapters.

Mutating tools (book_session, cancel_booking) are wrapped with a LangGraph interrupt() so a human
must approve before the MCP call is made.
"""
from __future__ import annotations

import sys
from datetime import datetime
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt

from app import db
from app.config import ROOT, settings

MUTATING = {"book_session", "cancel_booking"}
_cache: list[BaseTool] | None = None


def mcp_client():
    from langchain_mcp_adapters.client import MultiServerMCPClient

    return MultiServerMCPClient({
        "booking": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(ROOT / "mcp_server" / "booking_server.py")],
            "cwd": str(ROOT),
            # the child only gets a minimal default env, so pass the DB path explicitly
            "env": {"WELLNESS_DB": str(settings.wellness_db)},
        }
    })


def _details(name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        if name == "book_session":
            return db.get_session(int(args["session_id"])) or {}
        if name == "cancel_booking":
            bid = int(args["booking_id"])
            return next((b for b in db.my_bookings(args.get("user_id", ""), include_past=True)
                         if b["booking_id"] == bid), {"booking_id": bid})
    except Exception:
        pass
    return {}


def with_confirmation(t: BaseTool) -> BaseTool:
    async def _run(**kwargs):
        if t.name == "book_session":  # don't ask the user to approve a session that can't be booked
            s = _details(t.name, kwargs)
            if not s:
                return (f"ERROR: session {kwargs.get('session_id')} does not exist. Call list_classes and "
                        "use a session_id from its results. Never guess one.")
            if s["starts_at"] < datetime.now().isoformat(timespec="minutes"):
                return f"ERROR: session {s['session_id']} has already started. Pick an upcoming session."
        decision = interrupt({"action": t.name, "args": kwargs, "details": _details(t.name, kwargs)})
        if not (isinstance(decision, dict) and decision.get("approved")):
            return (f"NOT DONE: the user chose 'Not now' for {t.name}. This was their choice, not an error. "
                    "Do not retry. Briefly confirm nothing was changed and offer another time or class.")
        return await t.ainvoke(kwargs)

    return StructuredTool(
        name=t.name,
        description=t.description + " (Requires user confirmation; the app will ask them.)",
        args_schema=t.args_schema,
        coroutine=_run,
    )


async def booking_tools(confirm: bool = True) -> list[BaseTool]:
    global _cache
    if _cache is None:
        _cache = await mcp_client().get_tools()
    return [with_confirmation(t) if confirm and t.name in MUTATING else t for t in _cache]
