"""The FastMCP booking server: in-process tool calls and one real stdio round-trip."""
import json

from mcp_server import booking_server as srv


def _payload(result):
    """FastMCP.call_tool returns (content_blocks, structured) in recent mcp versions."""
    if isinstance(result, tuple):
        structured = result[1]
        if isinstance(structured, dict) and "result" in structured:
            return structured["result"]
        return structured
    return json.loads(result[0].text)


async def test_list_and_book_in_process(future_session):
    sessions = _payload(await srv.mcp.call_tool("list_classes", {}))
    assert sessions and "session_id" in sessions[0]
    ok = _payload(await srv.mcp.call_tool("book_session", {"user_id": "lena", "session_id": future_session["session_id"]}))
    assert ok["ok"] is True
    dup = _payload(await srv.mcp.call_tool("book_session", {"user_id": "lena", "session_id": future_session["session_id"]}))
    assert dup["ok"] is False and "Already booked" in dup["error"]
    mine = _payload(await srv.mcp.call_tool("my_bookings", {"user_id": "lena"}))
    assert len(mine) == 1


async def test_stdio_roundtrip_via_langchain_adapter(future_session):
    from app.tools.booking_tools import mcp_client

    tools = {t.name: t for t in await mcp_client().get_tools()}
    assert {"list_classes", "book_session", "cancel_booking", "my_bookings"} <= set(tools)
    out = await tools["get_session"].ainvoke({"session_id": future_session["session_id"]})
    assert str(future_session["session_id"]) in str(out)


async def test_list_classes_rejects_reversed_range():
    out = _payload(await srv.mcp.call_tool("list_classes", {"start_date": "2026-12-27", "end_date": "2026-01-03"}))
    assert "error" in out[0] and "before start_date" in out[0]["error"]


async def test_list_classes_never_returns_a_bare_empty_list(future_session):
    # No class is 'advanced': the guessed level is dropped (with a note) instead of returning nothing.
    day = future_session["starts_at"][:10]
    out = _payload(await srv.mcp.call_tool("list_classes", {"start_date": day, "class_type": "strength", "level": "advanced"}))
    assert "note" in out[0] and "all levels" in out[0]["note"]
    assert out[1:] and all(x["class_type"] == "strength" for x in out[1:])
    none = _payload(await srv.mcp.call_tool("list_classes", {"start_date": day, "class_type": "underwater basket weaving"}))
    assert len(none) == 1 and "do not invent" in none[0]["note"]
