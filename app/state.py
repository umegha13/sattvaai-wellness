from __future__ import annotations

import operator
from typing import Annotated, Any

from langgraph.graph import MessagesState

RESET = {"type": "__reset__"}


def trace_reducer(old: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Append trace events; a leading RESET marker starts a fresh trace for the new turn."""
    old, new = old or [], new or []
    if new and new[0] == RESET:
        return list(new[1:])
    return old + new


def parts_reducer(old: list[dict] | None, new: list[dict] | None) -> list[dict]:
    old, new = old or [], new or []
    if new and new[0] == RESET:
        return list(new[1:])
    return old + new


class WellnessState(MessagesState):
    user_id: str
    user_profile: dict[str, Any]
    memories: list[dict[str, Any]]
    active_agent: str
    hops: int
    trace: Annotated[list[dict[str, Any]], trace_reducer]
    plan_parts: Annotated[list[dict[str, Any]], parts_reducer]


__all__ = ["WellnessState", "RESET", "trace_reducer", "operator"]
