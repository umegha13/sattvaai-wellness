from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.config import settings
from app.embeddinggemma import EmbeddingGemma


class MissingCredentials(RuntimeError):
    pass


def require(flag: bool, what: str) -> None:
    if not flag:
        raise MissingCredentials(f"{what} is not configured - fill it in .env (see .env.example)")


def _chat(model: str, provider: str, api_key: str, base_url: str, classifier: bool = False) -> BaseChatModel:
    """Chat model for one provider: Mistral (native client), or any OpenAI-compatible API
    (OpenAI, OpenRouter, Ollama's /v1 endpoint)."""
    if provider == "mistral":
        require(bool(api_key), "MISTRAL_API_KEY")
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=model, api_key=api_key, max_retries=3,
                             **({"temperature": 0} if classifier else {}))
    require(bool(api_key), "OPENROUTER_API_KEY (or OPENAI_API_KEY)")
    # Local models are steadier with less sampling randomness (Ollama's default is 0.8).
    # Classifiers (guardrail, routing, extraction) get 0: same input -> same decision.
    temperature = 0 if classifier else 0.3 if provider == "ollama" else None
    return ChatOpenAI(model=model, api_key=api_key, base_url=base_url or None, temperature=temperature,
                      max_retries=3)


@lru_cache
def chat_model() -> BaseChatModel:
    s = settings
    return _chat(s.chat_model, s.llm_provider, s.llm_api_key, s.llm_base_url)


@lru_cache
def router_model() -> BaseChatModel:
    s = settings
    return _chat(s.router_model, s.router_provider, s.router_api_key, s.router_base_url, classifier=True)


@lru_cache
def embeddings() -> EmbeddingGemma:
    """Local Ollama embeddinggemma (768-d, unit-normalised). Documents and queries get different
    task prefixes (see app/embeddinggemma.py), so always use embed_documents for indexing and
    embed_query for searching."""
    return EmbeddingGemma(host=settings.ollama_host, model=settings.embedding_model)
