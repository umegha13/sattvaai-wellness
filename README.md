# SattvaAI: a multi-agent wellness assistant

*Personalized wellness, simplified.*

SattvaAI is a health, fitness and nutrition assistant built with **LangGraph** and **LangChain**. Behind one chat, four specialist agents each use a different retrieval or tool technique. A supervisor routes each request, a guardrail stops emergencies, and a three-layer memory keeps track of the person.

| Agent | Job | Technique |
|---|---|---|
| **Booking** | Browse the class schedule, book, cancel | **MCP**: FastMCP server over SQLite (`mcp_server/booking_server.py`) via `langchain-mcp-adapters`. Book and cancel pause for human approval (`interrupt()`). |
| **Meal planner** | Meal plans, recipes, food logging | **RAG**: Pinecone hybrid search (dense + BM25) with hosted reranking and allergen/diet filters. Exact macros come from `data/foods.csv`; plans are validated in code. |
| **Coach** | Injuries, rehab, general wellbeing | **GraphRAG**: Neo4j text-to-Cypher (`GraphCypherQAChain`) plus a vector index for fuzzy entity lookup |
| **Workout planner** | Training plans, exercise swaps, class suggestions | **LangChain tools**: fixed, parameterised Cypher over the same Neo4j graph |

Around the agents:

- **Guardrail:** red-flag symptoms or off-topic requests get a fixed reply before any agent runs.
- **Three-layer memory:**
  - the LangGraph checkpointer holds the conversation thread
  - Mem0 holds soft long-term facts ("hates burpees", "loves swimming")
  - the SQLite profile holds hard constraints (allergies, injuries, diet), and every plan is checked against it
- **Parallel `plan_week`:** the meal and workout agents run at the same time via `Send`, then their plans are merged.
- **Tracking:** meal, workout and body logs, a progress view, and **Snap a meal** (photo → macros).
- **Wrapped:** a year-in-review story built from each person's logs, bookings and memories.
- **Full transparency:** every routing decision, tool call, retrieved document and Cypher query is shown under the hood, printed live in the terminal, and logged to `logs/traces.jsonl`.

![SattvaAI architecture](docs/architecture.svg)

More detail:
- **[docs/DESIGN_SUMMARY.md](docs/DESIGN_SUMMARY.md)**: problem statement, architecture, data model, prompts and failure modes

## Setup

```bash
uv sync
cp .env.example .env        # then fill in the keys below
ollama pull embeddinggemma  # local embeddings
```

What you need:

| Service | Used for | `.env` |
|---|---|---|
| **OpenRouter** | all chat LLM calls: agents, supervisor, guardrail, Mem0 extraction (default `openai/gpt-4.1-mini`) | `OPENROUTER_API_KEY` |
| **Ollama** (local) | all embeddings: `embeddinggemma`, 768-d, for Pinecone, the Neo4j vector index and Mem0 | `OLLAMA_HOST` |
| **Pinecone** (serverless, free tier is fine) | recipe and guide RAG, plus the Mem0 vector store. The scripts create `wellness-knowledge` and `wellness-memory`. | `PINECONE_API_KEY` |
| **Neo4j** (AuraDB Free or local 5.x) | the exercise knowledge graph | `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` |

Other model providers are supported through `LLM_PROVIDER` / `ROUTER_PROVIDER` (`openrouter`, `openai`, `mistral`, or fully local `ollama`). See the comments in `.env.example`.

### First run

```bash
uv run python scripts/seed_sqlite.py --reset     # classes, 4 weeks of sessions, 3 personas, 21 days of logs
uv run python -m scripts.setup_nltk              # one-time: NLTK data for BM25 → data/nltk_data
uv run python scripts/ingest_pinecone.py         # recipes + guides + exercise docs → Pinecone (dense + sparse)
uv run python scripts/seed_neo4j.py              # knowledge graph + node embeddings + vector index
uv run python scripts/seed_personas.py           # past conversations → Mem0 memories per persona
uv run streamlit run ui/streamlit_app.py         # the app
```

## Using the app

Pick a person on the left: **Priya** (vegetarian runner, peanut and tree-nut allergy), **Marcus** (lifter with knee pain) or **Lena** (beginner, pescatarian, dairy and ibuprofen allergies, lower back pain). You can also add your own.

| Tab | What's there |
|---|---|
| 🌿 Home | A dashboard of the person's week, or a welcome for new people |
| 📅 Classes | The class calendar and the person's bookings |
| 📈 Progress | Meal, workout and body logs against targets |
| 🎁 Wrapped | The year in review |
| 👤 Me | Profile (hard constraints) and Mem0 memories, which you can delete |
| 🔍 Under the hood | The full trace of the last turn, the knowledge-graph view, evals and system status |

The chat opens from the floating 💬 button and docks on the right, with **New conversation** and **📷 Snap a meal** inside it. Some things to try:

- *"Show me yoga classes next week and book Tuesday's."* → MCP tools, then an approve/decline card
- *"My knee hurts when I run downhill, what should I avoid?"* (as Marcus) → GraphRAG with LLM-written Cypher
- *"Plan my week."* → meal and workout agents in parallel
- *"I have crushing chest pain while running."* → stopped at the guardrail

### Other entry points

- `PYTHONPATH=. uv run python scripts/ask.py --user marcus "My knee hurts when I squat"` asks one question from the terminal, with the live trace.
  - `--new` starts a new thread.
  - `--prompts` prints every prompt sent to the LLM.
- `uv run python -m app.cli --user marcus` opens a terminal chat (REPL) on the same graph.
- `uv run python -m scripts.try_tools <command>` calls each agent's tools directly, with no chat LLM: `booking`, `recipes`, `macros`, `safe`, `alts`, `rehab`, `entities`, `exdocs`, `memories`. Run it with `-h` to list them.
- `uv run python scripts/ingest_pinecone.py --dump` writes every Pinecone record (the exact embedded text plus metadata) to `data/rendered_docs/` without contacting any service. `--recreate` rebuilds the index.
- `uv run mcp dev mcp_server/booking_server.py` opens the MCP Inspector for the booking server.
- `uv run python scripts/ingest_llm_graph.py` builds an optional *LLM-extracted* graph for comparison with the curated one. It needs `uv add langchain-experimental`.
- `python3 scripts/make_architecture_svg.py` regenerates `docs/architecture.svg`.

## Tests and evals

```bash
uv run pytest              # offline: SQLite, MCP (in-process + stdio), nutrition/validator, graph flow with fake models, UI render
uv run pytest -m live      # needs credentials + seeded services: Pinecone, Neo4j, GraphRAG, routing, constraint extraction
uv run python -m evals.run # eval suites → evals/results.json (shown under the hood → Evals)
```

The eval suites:

- **routing**: 31 labelled prompts, scored on supervisor accuracy.
- **rag_vs_graphrag**: 15 one-hop and two-hop questions, with ground truth from `data/graph/graph_data.json`. Pinecone RAG is compared with Neo4j GraphRAG on name recall and an LLM-judge score.
- **retrieval**: hit@3 and MRR for `dense`, `hybrid` and `hybrid_rerank`.
- **meal_constraints**: meal plans for each persona with **Mem0 empty**. The target is 0 allergen violations.

## Project layout

```
app/            graph (guardrail, supervisor, memory nodes), agents/, tools/, RAG, graph store, Mem0, Wrapped
mcp_server/     FastMCP booking server (stdio)
ui/             Streamlit app, theme and assets
scripts/        seeding, ingestion, CLI and helper scripts
evals/          eval datasets and runner
tests/          offline and live tests
data/           seed data: foods, portions, recipes, nutrition guides, graph data (generated DBs are git-ignored)
docs/           design summary, architecture diagram
```

## Learning notes

### Pinecone

- **One index, several namespaces.**
  - `nutrition` holds recipes and guides.
  - `exercise-docs` holds the same exercise facts as the graph, written as prose for the RAG vs GraphRAG eval.
  - Mem0 gets its own index.
- **Hybrid search** needs the `dotproduct` metric.
  - Each record stores dense `values` plus BM25 `sparse_values`. BM25 is fitted locally and saved to `data/bm25_params.json`.
  - At query time both vectors are scaled by `alpha` (`HYBRID_ALPHA`).
  - `alpha=1` is pure semantic search; lower values weight keywords more.
- **Metadata filters** enforce hard constraints at retrieval time: `{"allergens": {"$nin": [...]}, "diet": {"$in": [...]}}`. Recipes with no allergens store `["none"]`, because empty lists can't be filtered.
- **Reranking** (`pc.inference.rerank`, `bge-reranker-v2-m3`): fetch 3× the results, then rerank down to k. The trace shows both orderings.

### Neo4j

- **Graph model:**
  - `(:Exercise)-[:TARGETS]->(:Muscle)-[:PART_OF]->(:BodyRegion)`
  - `(:Exercise)-[:AGGRAVATES|SAFE_FOR|REHAB_FOR]->(:Injury)`
  - `(:Exercise)-[:REQUIRES]->(:Equipment)`
  - `(:ClassType)-[:FEATURES]->(:Exercise)`
  - `ALTERNATIVE_TO`
  - In total, 107 nodes and 382 relationships.
- **Fixed vs generated Cypher:**
  - Fixed Cypher (the workout agent, `app/graph_store.py`) is predictable, parameterised and safe.
  - Generated Cypher (the coach, `GraphCypherQAChain`) is flexible but can be wrong; `validate_cypher=True` fixes relationship directions.
  - Compare the two side by side under the hood.
- The `entity_embedding` **vector index** maps fuzzy phrases ("pain behind my kneecap") to the node `knee pain` before Cypher runs.
- Things to try in the Neo4j console:
  - `MATCH p=(e:Exercise)-[:AGGRAVATES]->(:Injury {name:'knee pain'}) RETURN p`
  - `MATCH (c:ClassType)-[:FEATURES]->(e)-[:AGGRAVATES]->(i:Injury {name:'wrist pain'}) RETURN c.name, collect(e.name)`

### Mem0 and the memory layers

- Mem0 extracts facts from each turn with an LLM. It then adds new facts, updates changed ones and deletes stale ones, and finds them later by similarity.
- **Similarity search can miss.** So safety-critical facts (allergies, injuries, diet) are *promoted* to the SQLite profile, which every agent reads on every turn. Only first-person statements are promoted: "my knee hurts" counts, but "what helps knee pain?" doesn't.
- Allergies are enforced in three places:
  1. Pinecone filters
  2. `validate_plan`
  3. the system prompt
- **Mem0 2.x removed graph memory.** So Mem0 uses Pinecone only, and Neo4j is used only for the exercise knowledge graph.
