import importlib

import pytest

MODULES = ["app.config", "app.db", "app.nutrition", "app.rag", "app.graph_store", "app.memory", "app.state",
           "app.graph", "app.cli", "app.vision", "app.tools.profile", "app.tools.nutrition_tools",
           "app.tools.graph_tools", "app.tools.booking_tools", "app.agents.booking", "app.agents.meal",
           "app.agents.workout", "app.agents.coach", "mcp_server.booking_server", "evals.datasets", "evals.run",
           "scripts.seed_sqlite", "scripts.ingest_pinecone", "scripts.seed_neo4j", "scripts.seed_personas"]


@pytest.mark.parametrize("name", MODULES)
def test_imports(name):
    importlib.import_module(name)


def test_eval_datasets_shape():
    from evals.datasets import RETRIEVAL, ROUTING, graph_questions

    assert len(ROUTING) >= 30
    assert len(graph_questions()) == 15
    assert {lbl for _, lbl in ROUTING} == {"booking", "meal", "workout", "coach", "plan_week", "FINISH"}
    assert len(RETRIEVAL) >= 12


def test_all_graph_names_in_questions_exist():
    from evals.datasets import graph_data, graph_questions

    g = graph_data()
    names = {e["name"] for e in g["exercises"]} | {c["name"] for c in g["class_types"]}
    for q in graph_questions():
        assert set(q["expected"]) <= names


def test_embeddings_use_local_embeddinggemma():
    from app.config import settings
    from app.embeddinggemma import EmbeddingGemma
    from app.llm import embeddings

    assert isinstance(embeddings(), EmbeddingGemma)
    assert embeddings().model == settings.embedding_model == "embeddinggemma"
    assert settings.embedding_dims == 768


def test_openrouter_settings(monkeypatch):
    import importlib

    import app.config as cfg

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("ROUTER_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-4.1")
    monkeypatch.setenv("OPENAI_ROUTER_MODEL", "google/gemini-2.5-flash")
    monkeypatch.setenv("OPENROUTER_CHAT_MODEL", "")    # blank -> falls back to OPENAI_* names
    monkeypatch.setenv("OPENROUTER_ROUTER_MODEL", "")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    s = importlib.reload(cfg).Settings()
    try:
        assert s.llm_provider == "openrouter" and s.llm_api_key == "sk-or-test"
        assert s.llm_base_url == cfg.OPENROUTER_BASE_URL
        assert s.chat_model == "openai/gpt-4.1"          # bare OpenAI name gets prefixed
        assert s.router_model == "google/gemini-2.5-flash"  # full ids pass through
    finally:
        monkeypatch.undo()
        importlib.reload(cfg)


def test_ollama_provider_settings(monkeypatch):
    import importlib

    import app.config as cfg

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("ROUTER_PROVIDER", "ollama")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-ignored")
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "mistral-small3.2")
    monkeypatch.setenv("OLLAMA_ROUTER_MODEL", "mistral-nemo")
    s = importlib.reload(cfg).Settings()
    try:
        assert s.llm_provider == "ollama" and s.llm_base_url.endswith(":11434/v1")
        assert (s.chat_model, s.router_model) == ("mistral-small3.2", "mistral-nemo")
    finally:
        monkeypatch.undo()
        importlib.reload(cfg)


def test_mistral_provider_settings(monkeypatch):
    import importlib

    import app.config as cfg

    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    monkeypatch.setenv("ROUTER_PROVIDER", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.delenv("MISTRAL_CHAT_MODEL", raising=False)
    monkeypatch.delenv("MISTRAL_ROUTER_MODEL", raising=False)
    try:
        s = importlib.reload(cfg).Settings()
        assert s.llm_provider == "mistral" and s.has_llm
        assert (s.chat_model, s.router_model) == ("mistral-medium-latest", "mistral-small-latest")
        import app.llm as llm
        from langchain_mistralai import ChatMistralAI
        importlib.reload(llm)
        llm.settings = s
        assert isinstance(llm._chat(s.router_model, "mistral", "test-key", ""), ChatMistralAI)
    finally:
        monkeypatch.undo()
        importlib.reload(cfg)
        importlib.reload(__import__("app.llm", fromlist=["x"]))


def test_agents_and_router_can_use_different_providers(monkeypatch):
    import importlib

    import app.config as cfg

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_CHAT_MODEL", "mistralai/mistral-large-4-0")
    monkeypatch.setenv("ROUTER_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_ROUTER_MODEL", "mistral-small3.2")
    try:
        s = importlib.reload(cfg).Settings()
        assert (s.llm_provider, s.chat_model, s.llm_base_url) == (
            "openrouter", "mistralai/mistral-large-4-0", cfg.OPENROUTER_BASE_URL)
        assert (s.router_provider, s.router_model, s.router_api_key) == ("ollama", "mistral-small3.2", "ollama")
        assert s.router_base_url.endswith(":11434/v1") and s.has_llm
    finally:
        monkeypatch.undo()
        importlib.reload(cfg)
