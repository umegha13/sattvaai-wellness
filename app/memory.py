"""Long-term memory via Mem0 (open-source library), stored in Pinecone.

Note: Mem0 2.x removed its graph-memory backend, so Mem0 uses Pinecone only. Neo4j remains the
exercise knowledge graph.

Fact extraction runs on a local Ollama model by default (MEMORY_LLM_PROVIDER/MEMORY_LLM_MODEL).
If Pinecone (or, for a hosted memory LLM, the LLM key) isn't configured, a no-op memory is returned so the app still runs.
Hard constraints (allergies, injuries) are NOT trusted to Mem0 - see app/db.py profiles.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Protocol

from app.config import ROOT, settings

log = logging.getLogger(__name__)

CUSTOM_INSTRUCTIONS = """You extract long-term facts about the user for a health, fitness and nutrition coach.
Remember: food likes/dislikes, food or drug allergies and intolerances, injuries (body part, when),
surgeries, how past meal plans or workouts went, exercises they enjoy or hate, schedule preferences,
goals and progress milestones.
Only store lasting facts the user stated about themselves. A good test: would this still be true and
useful in a month?
Store nothing for:
- questions and requests, including what the user is looking for right now ("show me yoga classes
  this week", "give me a chicken recipe", "I'm looking for a beginner class")
- class schedules, bookings and cancellations (the booking system records those)
- plans, recipes or advice the app suggested
- daily logs: meals eaten, workouts done, weight, sleep, mood, water (recorded elsewhere)
- small talk
A preference stated in passing still counts ("I prefer morning classes", "I hate burpees").
Write each fact as a short third-person sentence, and don't repeat a fact that is already stored."""


class MemoryBackend(Protocol):
    enabled: bool

    def search(self, query: str, user_id: str, limit: int = 6) -> list[dict[str, Any]]: ...
    def add(self, messages: list[dict[str, str]], user_id: str) -> list[dict[str, Any]]: ...
    def all(self, user_id: str) -> list[dict[str, Any]]: ...
    def delete(self, memory_id: str) -> None: ...


class NullMemory:
    enabled = False

    def search(self, query, user_id, limit=6):
        return []

    def add(self, messages, user_id):
        return []

    def all(self, user_id):
        return []

    def delete(self, memory_id):
        return None


def _results(out: Any) -> list[dict[str, Any]]:
    if isinstance(out, dict):
        return list(out.get("results", []))
    return list(out or [])


def _llm_config() -> dict[str, Any]:
    if settings.memory_llm_provider == "ollama":  # local model via Ollama
        return {"provider": "ollama", "config": {"model": settings.memory_llm_model,
                                                 "ollama_base_url": settings.ollama_host,
                                                 "temperature": 0.1, "max_tokens": 2000}}
    if settings.router_provider == "mistral":  # Mem0 has no Mistral provider; it accepts any LangChain model
        from app.llm import router_model
        return {"provider": "langchain", "config": {"model": router_model()}}
    # OpenAI-compatible chat provider (OpenRouter or OpenAI) - same key/base URL as the agents
    return {"provider": "openai", "config": {"model": settings.router_model,
                                             "api_key": settings.router_api_key,
                                             "openai_base_url": settings.router_base_url or None}}


class Mem0Memory:
    enabled = True

    def __init__(self) -> None:
        from mem0 import Memory

        config = {
            "llm": _llm_config(),
            "embedder": {"provider": "ollama", "config": {"model": settings.embedding_model,
                                                           "ollama_base_url": settings.ollama_host,
                                                           "embedding_dims": settings.embedding_dims}},
            "vector_store": {"provider": "pinecone", "config": {
                "collection_name": settings.pinecone_memory_index,
                "embedding_model_dims": settings.embedding_dims,
                "api_key": settings.pinecone_api_key,
                "serverless_config": {"cloud": settings.pinecone_cloud, "region": settings.pinecone_region},
                "metric": "cosine",
            }},
            "history_db_path": str(ROOT / "data" / "mem0_history.db"),
            "custom_instructions": CUSTOM_INSTRUCTIONS,
        }
        self._m = Memory.from_config(config)

    def search(self, query, user_id, limit=6):
        return _results(self._m.search(query, filters={"user_id": user_id}, top_k=limit))

    def add(self, messages, user_id):
        return _results(self._m.add(messages, user_id=user_id))

    def all(self, user_id):
        return _results(self._m.get_all(filters={"user_id": user_id}, top_k=200))

    def delete(self, memory_id):
        self._m.delete(memory_id)


@lru_cache
def memory() -> MemoryBackend:
    needs_llm_key = settings.memory_llm_provider != "ollama"
    if not settings.has_pinecone or (needs_llm_key and not settings.has_llm):
        log.warning("Mem0 disabled: PINECONE_API_KEY is required (plus an LLM key unless MEMORY_LLM_PROVIDER=ollama)")
        return NullMemory()
    try:
        return Mem0Memory()
    except Exception as e:  # keep the demo alive; surface in the UI
        log.exception("Mem0 init failed: %s", e)
        return NullMemory()
