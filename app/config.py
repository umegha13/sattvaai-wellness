"""Central settings, loaded from .env. Nothing here talks to a network."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

load_dotenv(ROOT / ".env")
# NLTK data for BM25 (pinecone-text) lives in the project: uv run python -m scripts.setup_nltk
os.environ.setdefault("NLTK_DATA", str(DATA_DIR / "nltk_data"))


def _env(name: str, default: str = "") -> str:
    # strip inline comments like "gpt-4.1   # agents"
    return os.getenv(name, default).split("#", 1)[0].strip()


def _path(name: str, default: str) -> Path:
    p = Path(_env(name, default))
    return p if p.is_absolute() else ROOT / p


# Chat LLMs. LLM_PROVIDER = mistral | ollama | openrouter | openai picks the agents' model;
# ROUTER_PROVIDER (default: same as LLM_PROVIDER) picks the supervisor/guardrail/extraction model,
# so agents can run in the cloud while the small classifier calls stay local.
# Unset LLM_PROVIDER -> the first of mistral / openrouter / openai whose API key is set.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_OLLAMA_HOST = _env("OLLAMA_HOST", "http://localhost:11434")
_PROVIDER = (_env("LLM_PROVIDER") or ("mistral" if _env("MISTRAL_API_KEY") else
                                     "openrouter" if _env("OPENROUTER_API_KEY") else "openai")).lower()
_ROUTER_PROVIDER = (_env("ROUTER_PROVIDER") or _PROVIDER).lower()


def _provider(name: str) -> tuple[str, str, str, str]:
    """(api_key, base_url, chat_model, router_model) for one provider."""
    if name == "mistral":  # Mistral La Plateforme via langchain-mistralai (see app/llm.py)
        return (_env("MISTRAL_API_KEY"), "", _env("MISTRAL_CHAT_MODEL", "mistral-medium-latest"),
                _env("MISTRAL_ROUTER_MODEL", "mistral-small-latest"))
    if name == "ollama":  # local models through Ollama's OpenAI-compatible endpoint
        return ("ollama", f"{_OLLAMA_HOST.rstrip('/')}/v1", _env("OLLAMA_CHAT_MODEL", "mistral-nemo"),
                _env("OLLAMA_ROUTER_MODEL", "mistral-nemo"))
    if name == "openrouter":
        # OpenRouter ids are "<provider>/<model>", so bare OpenAI names get an "openai/" prefix
        fix = lambda m: m if "/" in m else f"openai/{m}"  # noqa: E731
        return (_env("OPENROUTER_API_KEY"), _env("OPENAI_BASE_URL") or OPENROUTER_BASE_URL,
                fix(_env("OPENROUTER_CHAT_MODEL") or _env("OPENAI_CHAT_MODEL", "gpt-4.1")),
                fix(_env("OPENROUTER_ROUTER_MODEL") or _env("OPENAI_ROUTER_MODEL", "gpt-4.1-mini")))
    return (_env("OPENAI_API_KEY"), _env("OPENAI_BASE_URL"), _env("OPENAI_CHAT_MODEL", "gpt-4.1"),
            _env("OPENAI_ROUTER_MODEL", "gpt-4.1-mini"))


_KEY, _BASE, _CHAT, _ = _provider(_PROVIDER)
_RKEY, _RBASE, _, _ROUTER = _provider(_ROUTER_PROVIDER)


@dataclass(frozen=True)
class Settings:
    llm_provider: str = _PROVIDER
    llm_api_key: str = _KEY
    llm_base_url: str = _BASE
    chat_model: str = _CHAT          # agents, Cypher generation, vision, eval judge
    router_model: str = _ROUTER      # supervisor, guardrail, constraint promotion
    router_provider: str = _ROUTER_PROVIDER
    router_api_key: str = _RKEY
    router_base_url: str = _RBASE

    # Embeddings: local Ollama (embeddinggemma), see app/embeddinggemma.py
    ollama_host: str = _OLLAMA_HOST
    embedding_model: str = _env("EMBEDDING_MODEL", "embeddinggemma")
    embedding_dims: int = int(_env("EMBEDDING_DIMS", "768") or 768)

    # Mem0 fact-extraction LLM: "ollama" (local, default) or "llm" (the chat provider above)
    memory_llm_provider: str = _env("MEMORY_LLM_PROVIDER", "ollama").lower()
    memory_llm_model: str = _env("MEMORY_LLM_MODEL", "mistral-nemo")

    pinecone_api_key: str = _env("PINECONE_API_KEY")
    pinecone_index: str = _env("PINECONE_INDEX", "wellness-knowledge")
    pinecone_memory_index: str = _env("PINECONE_MEMORY_INDEX", "wellness-memory")
    pinecone_cloud: str = _env("PINECONE_CLOUD", "aws")
    pinecone_region: str = _env("PINECONE_REGION", "us-east-1")
    rerank_model: str = _env("PINECONE_RERANK_MODEL", "bge-reranker-v2-m3")
    hybrid_alpha: float = float(_env("HYBRID_ALPHA", "0.7") or 0.7)

    neo4j_uri: str = _env("NEO4J_URI")
    neo4j_username: str = _env("NEO4J_USERNAME", "neo4j")
    neo4j_password: str = _env("NEO4J_PASSWORD")
    neo4j_database: str = _env("NEO4J_DATABASE", "neo4j")

    langsmith_api_key: str = _env("LANGSMITH_API_KEY")
    langsmith_project: str = _env("LANGSMITH_PROJECT", "sattvaai-wellness")

    wellness_db: Path = _path("WELLNESS_DB", "data/wellness.db")
    checkpoint_db: Path = _path("CHECKPOINT_DB", "data/checkpoints.db")

    @property
    def has_llm(self) -> bool:
        return bool(self.llm_api_key and self.router_api_key)

    @property
    def has_pinecone(self) -> bool:
        return bool(self.pinecone_api_key)

    @property
    def has_neo4j(self) -> bool:
        return bool(self.neo4j_uri and self.neo4j_password)


settings = Settings()

# Namespaces inside the knowledge index
NS_RECIPES = "nutrition"
NS_EXERCISE_DOCS = "exercise-docs"  # plain-text version of the graph, used for the RAG-vs-GraphRAG eval

# Avoid noisy 401s from LangSmith while the key is still blank.
if not settings.langsmith_api_key:
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ.pop("LANGCHAIN_TRACING_V2", None)
