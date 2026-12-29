# SattvaAI: a multi-agent wellness assistant

*Personalized wellness, simplified.*

**Code:** `sattvaai-wellness` repo · **Data:** class schedule and profiles (SQLite), recipes and nutrition guides (Pinecone), exercise knowledge graph (Neo4j), long-term memories (Mem0)

---

## 1. Executive summary

SattvaAI is a wellness assistant built with **LangGraph** and **LangChain**. Behind a single chat there are four specialist agents, and each one uses a different technique:

- **Booking:** MCP tools
- **Meal planning:** RAG on Pinecone
- **Injury and recovery coaching:** GraphRAG on Neo4j
- **Workout planning:** fixed Cypher tools

A **supervisor** routes each request and can chain specialists. A **guardrail** stops medical emergencies and off-topic requests before any agent runs. Three layers of memory make the assistant personal:

- the conversation thread
- soft preferences in Mem0
- hard constraints in a profile

Bookings and cancellations pause for **human approval**. Meal plans are **checked by code**: allergens, diet and calorie targets are enforced. The **Streamlit** UI includes a dashboard, class calendar, progress logs, a year-end **Wrapped**, and an "Under the hood" view that shows every routing decision, tool call, retrieved document and Cypher query.

## 2. Problem statement

### The wellness juggling act

Most people's health routine is spread across many separate apps. A typical week might involve:

| The job | The usual tool | What it knows about you |
|---|---|---|
| Booking a class | a gym booking app | your membership number |
| Planning meals | a calorie tracker | yesterday's sandwich |
| Training | a generic workout PDF | nothing at all |
| "Why does my knee hurt?" | a web search at 11 pm | your location, sadly |

Each tool is fine on its own. The trouble is that **none of them talk to each other, and none of them know you.** The gaps are where things go wrong:

- **Unsafe suggestions.** The meal app offers a satay bowl to someone with a peanut allergy. The workout app prescribes jump squats to someone nursing a sore knee.
- **No memory.** Every conversation starts from zero, so you explain your bad back for the fifth time this month.
- **Planning falls to you.** You make the links yourself: this injury rules out that class, so book the other one, and adjust Thursday's dinner around it.

### Why a general-purpose chatbot isn't the answer

An LLM chatbot can talk about all of these topics, but on its own it isn't reliable enough to act on:

- **It does arithmetic by guesswork.** "About 2,000 kcal" can easily be 2,400.
- **It invents details.** Recipes, exercises and class times can be made up.
- **It forgets what matters for safety.** An allergy mentioned three chats ago may not reach the next meal plan.
- **It has no access to real systems.** It can suggest a yoga class but can't book one.

### What SattvaAI does

SattvaAI combines these jobs into **one conversation that knows the person**. It works like a small expert team under a careful coordinator:

- **A specialist for each job:** booking, nutrition, training, and injury and recovery coaching. Each specialist works from real data: a live class schedule, curated recipes and nutrition guides, and an exercise knowledge graph that records which movements aggravate which injuries.
- **Hard constraints held in a profile.** Allergies, injuries and diet live in a profile, and every plan is checked against it in code. It doesn't depend on the model remembering.
- **Memory for everything else.** Likes, dislikes and past feedback are remembered across conversations ("hates burpees", "loves swimming").
- **Safety stops before anything else runs.** Chest pain gets a "please see a professional" reply, not a workout plan, and nothing is booked without your approval.
- **Every decision is visible.** Each routing choice, tool call, retrieved document and graph query can be inspected under the hood.

**In short:** SattvaAI helps you eat, train and recover safely, without giving the same history to five different apps.

## 3. Scope

**In scope**

- Chat in natural language through Streamlit, plus a CLI (`scripts/ask.py`).
- **Routing:**
  - a supervisor sends each request to booking, meal, workout or coach
  - it can chain several agents for multi-part requests (up to 4 hops)
- **Class booking:**
  - browse, book, cancel and list bookings through an MCP server
  - book and cancel need explicit approval
- **Meal plans and recipes:**
  - built from Pinecone hybrid search with reranking
  - allergen and diet filters
  - exact macros from a food table
  - a validated `MealPlan`
- **Injury questions:** answered by GraphRAG over Neo4j: LLM-generated Cypher plus vector-matched entry points.
- **Workout plans:** built from fixed, parameterised Cypher tools, filtered by injuries, equipment and level.
- **"Plan my week":** the meal and workout agents run in parallel, then their plans are merged.
- **Tracking:**
  - meals, workouts, weight, sleep, mood and water are logged from chat
  - progress dashboards and logs
  - meal photo → macros
- **Long-term memory:**
  - Mem0 holds preferences
  - an allergy or injury mentioned in chat is promoted to the profile
- **Safety guardrail** for red-flag symptoms and off-topic requests.
- **Sattva Wrapped:** a year-in-review computed from the person's own data.
- **Observability and evals:** a live terminal trace, a JSONL trace log, evals for routing, RAG vs GraphRAG, retrieval and allergen safety.

**Out of scope**

- Real authentication, payments, or multi-tenant accounts. People are chosen from a dropdown.
- Medical diagnosis or treatment. Sattva gives general wellness guidance only.
- Wearable or health-app integrations; data is logged through chat.
- Notifications, reminders, email.
- Production deployment, scaling, mobile apps.

## 4. High-level architecture

![SattvaAI architecture](architecture.svg)

<details>
<summary>Mermaid source (renders on GitHub / Obsidian / VS Code with a Mermaid extension)</summary>

```mermaid
flowchart TB
    UI["Streamlit UI: dashboard, classes, progress, Wrapped, docked chat"]
    CLI["CLI: scripts/ask.py"]

    subgraph ORCH["LangGraph orchestrator - checkpointed per thread"]
        GR["guardrail: ok / red_flag / out_of_scope"]
        END1(("fixed reply, END"))
        LM["load_memory: Mem0 search + profile"]
        SUP{"supervisor: structured Route"}
        BK["booking agent"]
        ML["meal agent"]
        WK["workout agent"]
        CO["coach agent"]
        MP["meal_part"]
        WP["workout_part"]
        MG["merge_plan"]
        SM["save_memory: Mem0 add + promote constraints"]
    end

    UI --> GR
    CLI --> GR
    GR -->|ok| LM
    GR -->|red_flag or out_of_scope| END1
    LM --> SUP
    SUP --> BK
    SUP --> ML
    SUP --> WK
    SUP --> CO
    SUP -->|plan_week, Send| MP
    SUP -->|plan_week, Send| WP
    MP --> MG
    WP --> MG
    BK --> SUP
    ML --> SUP
    WK --> SUP
    CO --> SUP
    MG --> SUP
    SUP -->|FINISH| SM

    MCP["FastMCP booking server"]
    SQL[("SQLite: classes, sessions, bookings, profiles, logs")]
    PC[("Pinecone: hybrid dense + BM25, rerank")]
    FT["foods.csv: nutrition_calc, MealPlan validator"]
    NEO[("Neo4j: exercise knowledge graph")]
    M0[("Mem0: vectors in Pinecone")]
    LS["logs/traces.jsonl + terminal trace"]

    BK ---|MCP stdio, interrupt for approval| MCP
    MCP --- SQL
    ML --- PC
    ML --- FT
    CO ---|LLM-written Cypher + vector index| NEO
    WK ---|fixed parameterised Cypher| NEO
    LM --- M0
    SM --- M0
    SUP -.->|traces| LS
```

</details>

| Agent | Job | Technique | Tools |
|---|---|---|---|
| **Booking** | browse, book, cancel classes | **MCP** (FastMCP over SQLite via `langchain-mcp-adapters`), with human approval | `list_classes`, `list_class_types`, `get_session`, `book_session`*, `cancel_booking`*, `my_bookings` |
| **Meal** | meal plans, recipes, food logging | **RAG**: Pinecone hybrid search + hosted reranker, metadata filters | `search_recipes`, `find_foods`, `nutrition_calc`, `submit_meal_plan` |
| **Coach** | injuries, pain, rehab, sleep, stress | **GraphRAG**: text-to-Cypher (`GraphCypherQAChain`) + Neo4j vector index | `find_graph_entities`, `ask_knowledge_graph`, `rehab_exercises` |
| **Workout** | training plans, swaps, class suggestions | **Fixed Cypher tools** over the same graph | `safe_exercises`, `exercise_alternatives`, `rehab_exercises`, `suitable_class_sessions` |

\* pauses for approval. Every agent also gets the profile tools (`get_profile`, `update_profile`) and the tracking tools (`log_meal`, `log_workout`, `log_metric`, `get_progress`).

**Why both GraphRAG and fixed Cypher on one graph?**

- The Coach handles open-ended questions ("what should I avoid with a sore knee?"), where an LLM-written query is flexible.
- The Workout planner must be safe and repeatable, so it only runs queries written in advance, with parameters.

Seeing both side by side is the core Neo4j lesson.

## 5. Runtime flow

1. **The UI loads.** Streamlit builds the graph once (`AsyncSqliteSaver` checkpointer, the MCP client, and the agent subgraphs) on a background event loop.
2. **The person sends a message.** It runs on that person's thread (`user_id`, `thread_id`). Each turn streams with `stream_mode=["messages","updates"]` and `subgraphs=True`, so tokens and steps appear live.
3. **`guardrail`.**
   - A small model classifies the message as `ok`, `red_flag` or `out_of_scope`.
   - Anything other than `ok` ends the turn with a fixed safety or scope reply.
4. **`load_memory`.**
   - Searches Mem0 using the message.
   - Loads the SQLite profile (allergies, injuries, diet, equipment, goals, targets).
   - Puts both into state so every agent prompt includes them.
5. **`supervisor`.**
   - Makes one structured call that returns `Route(next, reason)`.
   - Rules enforced in code:
     - at most 4 hops
     - each agent answers at most once per message
     - small talk finishes at hop 0
6. **The specialist agent** (a ReAct subgraph: model ⇄ ToolNode) calls its tools and replies. Control returns to the supervisor, which either chains to the next agent or finishes.
   - **Booking:** `book_session` and `cancel_booking` call `interrupt()`. The UI shows an approval card, and the graph resumes with `Command(resume={"approved": …})`.
   - **plan_week:** the supervisor fans out `Send("meal_part")` and `Send("workout_part")` in parallel. `merge_plan` then combines them.
7. **`save_memory`.**
   - Sends the person's message to Mem0, which decides what is worth keeping.
   - If an allergy, injury or diet change is detected, `promote_constraints` writes it to the profile.
8. **The UI shows the result.**
   - The reply is shown with a badge naming the specialist.
   - The trace for **Under the hood** is kept.
   - The terminal prints a summary ("🌿 Sattva replied · 21s · 9 LLM calls").
   - Every event is appended to `logs/traces.jsonl`.

## 6. Key components

| Path | Purpose |
|---|---|
| `app/graph.py` | The main graph: guardrail, load and save memory, supervisor routing, the parallel `plan_week` with `merge_plan`, and the checkpointer. |
| `app/agents/base.py` | A small, explicit ReAct subgraph shared by all specialists. Each agent's prompt gets the profile, memories and today's date. |
| `app/agents/{booking,meal,coach,workout}.py` | Instructions and tool list for each specialist. |
| `mcp_server/booking_server.py` | FastMCP server (stdio) exposing the class schedule and bookings over SQLite. |
| `app/tools/booking_tools.py` | Loads the MCP tools and wraps book/cancel with `interrupt()` so they need approval. |
| `app/rag.py`, `app/tools/nutrition_tools.py` | Pinecone hybrid search (dense embeddings + BM25 sparse) and hosted reranking. Allergen and diet filters are taken from the profile. |
| `app/nutrition.py` | Food table lookup, portion conversion (2 eggs → grams), the macro calculator, and the `MealPlan` validator. |
| `app/graph_store.py`, `app/tools/graph_tools.py` | Neo4j access: the GraphCypherQAChain, the vector index over node descriptions, and the fixed Cypher tools. |
| `app/memory.py` | Mem0 setup (Pinecone vector store) and its instructions for what counts as a lasting fact. |
| `app/db.py` | SQLite schema and queries: classes, sessions, bookings, profiles, meal/workout/metric logs, progress. |
| `app/wrapped.py` | Sattva Wrapped: year-in-review statistics, persona and nudge, computed by plain rules with no LLM. |
| `app/vision.py` | Meal photo → items, grams and macros. |
| `app/tracelog.py` | Terminal trace printer, LLM-call counter, and the JSONL trace log shared by the UI and CLI. |
| `ui/streamlit_app.py`, `ui/theme.py` | The UI (behaviour) and its look (CSS, cards, avatars, Wrapped slides). |
| `scripts/` | Seeding: `seed_sqlite.py`, `ingest_pinecone.py`, `seed_neo4j.py`, `seed_personas.py`. Plus the `ask.py` CLI. |
| `evals/` | Local eval suites: routing, RAG vs GraphRAG, retrieval hit rate, meal allergen safety. |

## 7. Data model

**Graph state: `WellnessState`** (extends `MessagesState`)

| Field | Purpose |
|---|---|
| `messages` | the conversation (checkpointed per thread) |
| `user_id` | who is talking |
| `user_profile` | hard constraints loaded from SQLite |
| `memories` | Mem0 hits for this turn |
| `active_agent`, `hops` | routing bookkeeping |
| `trace` | events shown in Under the hood and the logs |
| `plan_parts` | meal and workout parts collected during `plan_week` |

**Profile** (hard constraints, authoritative): `diet`, `food_allergies`, `dislikes`, `current_injuries`, `equipment`, `fitness_level`, `goals`, `daily_kcal_target`, `daily_protein_target_g`.

**Structured LLM outputs**

| Model | Fields | Used by |
|---|---|---|
| `Safety` | `verdict` (ok / red_flag / out_of_scope), `reason` | guardrail |
| `Route` | `next` (booking / meal / workout / coach / plan_week / FINISH), `reason` | supervisor |
| `MealPlan` → `Day` → `Meal` → `Item` | days, meals, `recipe_id`, items (`food` plus `grams`, or `count` with `unit`) | meal agent → `submit_meal_plan` |

**Memory layers**

| Layer | Holds | Store |
|---|---|---|
| Short-term | the current thread | LangGraph `AsyncSqliteSaver` (`data/checkpoints.db`) |
| Soft long-term | likes and dislikes, habits, history ("hates burpees", "trains after 6pm") | **Mem0**: vectors in the Pinecone index `wellness-memory` |
| Hard constraints | allergies, injuries, diet, equipment, targets | SQLite `profiles` |

**Knowledge sources**

- **Pinecone `wellness-knowledge`:** recipes and nutrition guides.
  - Metadata: `diet[]`, `meal_type`, `allergens[]`, `calories`.
  - Embedded locally with `embeddinggemma` (768 dimensions) plus BM25 sparse vectors.
- **Neo4j:** the exercise knowledge graph: 107 nodes and 382 relationships. The schema is below.

### Neo4j graph schema

The graph is curated rather than extracted. `scripts/seed_neo4j.py` loads `data/graph/graph_data.json`, so the graph is identical on every run.

```
                        ┌──────────────┐
                        │  ClassType   │
                        └──────┬───────┘
                               │ FEATURES
                               ▼
  ┌───────────┐  REQUIRES  ┌──────────────┐  TARGETS   ┌──────────┐  PART_OF  ┌──────────────┐
  │ Equipment │◄───────────│   Exercise   │───────────►│  Muscle  │──────────►│  BodyRegion  │
  └───────────┘            └──┬────────┬──┘            └──────────┘           └──────▲───────┘
                              │   ▲    │                                             │
               ALTERNATIVE_TO └───┘    │ AGGRAVATES                                  │
             (Exercise ↔ Exercise)     │ SAFE_FOR                                    │
                                       │ REHAB_FOR                                   │
                                       ▼                                             │
                                 ┌──────────┐                AFFECTS                 │
                                 │  Injury  │────────────────────────────────────────┘
                                 └──────────┘
```

**Node labels.** Every node also has the label `:Entity`, which carries `name`, `description` and a 768-dimension `embedding`. These feed the vector index.

| Label | Count | Properties | Examples |
|---|---:|---|---|
| `Exercise` | 52 | `name`, `level`, `description` | back squat, box squat, hip thrust, bird dog |
| `Muscle` | 17 | `name`, `description` | quadriceps, glutes, hamstrings, core |
| `BodyRegion` | 8 | `name`, `description` | legs, back, hips, shoulders, feet, core |
| `Injury` | 9 | `name`, `description` | knee pain, acl injury, lower back pain, ankle sprain |
| `Equipment` | 13 | `name`, `description` | bodyweight, barbell, dumbbells, box, resistance band, pool |
| `ClassType` | 8 | `name`, `description` | strength, yoga, pilates, hiit, aqua |

**Relationships.** None of them carry properties.

| Relationship | From → To | Count | Meaning |
|---|---|---:|---|
| `TARGETS` | Exercise → Muscle | 120 | the muscles an exercise works |
| `PART_OF` | Muscle → BodyRegion | 17 | where a muscle sits |
| `REQUIRES` | Exercise → Equipment | 57 | the equipment needed (`bodyweight` is its own node) |
| `AGGRAVATES` | Exercise → Injury | 46 | risky with that injury: excluded from plans |
| `SAFE_FOR` | Exercise → Injury | 51 | generally tolerated with that injury |
| `REHAB_FOR` | Exercise → Injury | 15 | commonly used in rehab for that injury |
| `ALTERNATIVE_TO` | Exercise → Exercise | 32 | similar movement pattern (treated as undirected) |
| `AFFECTS` | Injury → BodyRegion | 9 | the region an injury involves |
| `FEATURES` | ClassType → Exercise | 35 | exercises a studio class includes |
| **Total** | | **382** | |

**Indexes and constraints**

| Name | Type | On | Used for |
|---|---|---|---|
| `entity_embedding` | vector (768-d, cosine) | `:Entity(embedding)` | `find_graph_entities`: maps loose wording ("my knee hurts") to graph nodes |
| `exercise_name`, `injury_name`, `muscle_name`, `equipment_name`, `bodyregion_name`, `classtype_name` | uniqueness constraint and range index | `name` on each label | exact lookups and idempotent seeding (`MERGE`) |

All names are lowercase (`'knee pain'`, `'acl injury'`). The same text-only schema, `SCHEMA_HINT` in `app/graph_store.py`, is given to the LLM when it writes Cypher.

**How the agents use it**

| Question | Path through the graph | Who runs it |
|---|---|---|
| "What should I avoid with knee pain?" | `(Exercise)-[:AGGRAVATES]->(Injury)`, then `ALTERNATIVE_TO` for swaps | Coach: LLM-written Cypher (`ask_knowledge_graph`) |
| "Safe leg exercises for my knee with my equipment" | `TARGETS→Muscle→PART_OF→BodyRegion`, minus `AGGRAVATES`, filtered by `REQUIRES` and level, ranked by `SAFE_FOR` | Workout: fixed Cypher (`safe_exercises`) |
| "Rehab for an ankle sprain" | `(Exercise)-[:REHAB_FOR]->(Injury)` | Coach: fixed Cypher (`rehab_exercises`) |
| "Which class suits my injury?" | `(ClassType)-[:FEATURES]->(Exercise)-[:AGGRAVATES]->(Injury)`: a class with no risky exercises is suitable | Workout: fixed Cypher (`classes_for_injuries`) |

**Viewing it in Neo4j Aura.** In the Query tab:

```cypher
// the schema as a diagram
CALL db.schema.visualization()

// the full graph (107 nodes, 382 relationships)
MATCH (n) OPTIONAL MATCH (n)-[r]->(m) RETURN n, r, m

// one multi-hop answer: what aggravates knee pain, and the safer alternatives
MATCH p = (:Injury {name: "knee pain"})<-[:AGGRAVATES]-(:Exercise)-[:ALTERNATIVE_TO]-(:Exercise)
RETURN p LIMIT 25
```

## 8. Prompt design

**Supervisor** (abridged)

> You route requests in a wellness app to specialist agents. booking: browse, book or cancel classes… meal: meal plans, recipes, nutrition, logging food… workout: training plans, exercise swaps, logging workouts… coach: injuries, pain, rehab, general wellbeing… plan_week: BOTH a meal plan and a workout plan. FINISH: every part of the latest request has been handled. Multi-part requests: route to the agent for the next unhandled part… Don't add agents the user didn't ask for.

**Guardrail** (abridged)

> red_flag: possible medical emergency… chest pain, fainting, severe shortness of breath, sudden numbness, suspected fracture, eating-disorder crisis, self-harm… out_of_scope: anything not about the user's health, fitness, food, wellbeing or classes… ok: everything else, plus greetings and thanks.

**Meal agent** (key rules)

> Only suggest recipes that search_recipes returned. Every meal plan has exact ingredients and grams… use nutrition_calc for any arithmetic. Always call submit_meal_plan before you reply with a plan; if it returns errors, fix them and resubmit. Only show an accepted plan, with the totals it returned. You are not a doctor or dietitian.

**Guardrails beyond the prompt.** Safety is enforced in code wherever it matters:

- **Allergens and diet:** sent to Pinecone as metadata filters. `submit_meal_plan` rejects plans that contain an allergen, break the diet, or miss the calorie target by more than ±10%.
- **Injuries and equipment:** passed as parameters to fixed Cypher. The workout tools can't return an exercise that aggravates a listed injury.
- **Bookings:** a booking can't happen without the person clicking approve.
- **Red-flag symptoms:** they never reach an agent.
- **Routing:** a hop limit and an "answer once per message" rule stop loops.

## 9. Configuration

Settings come from `.env` (template: `.env.example`).

```
LLM_PROVIDER=openrouter              # agents: openrouter | openai | mistral | ollama
ROUTER_PROVIDER=openrouter           # supervisor, guardrail
OPENROUTER_API_KEY=…
OPENROUTER_CHAT_MODEL=openai/gpt-4.1-mini
OPENROUTER_ROUTER_MODEL=openai/gpt-4.1-mini
MEMORY_LLM_PROVIDER=llm              # Mem0 extraction uses the router model
OLLAMA_HOST=http://localhost:11434   # local embeddings
EMBEDDING_MODEL=embeddinggemma
EMBEDDING_DIMS=768
PINECONE_API_KEY=…
PINECONE_INDEX=wellness-knowledge
PINECONE_MEMORY_INDEX=wellness-memory
PINECONE_RERANK_MODEL=bge-reranker-v2-m3
HYBRID_ALPHA=0.7
NEO4J_URI=…
NEO4J_USERNAME=…
NEO4J_PASSWORD=…
NEO4J_DATABASE=…
WELLNESS_DB=data/wellness.db
CHECKPOINT_DB=data/checkpoints.db
```

**Model choices:**

- Hosted `gpt-4.1-mini` through OpenRouter handles all chat, routing and memory extraction. It's cheap, supports tool calling, and has vision for meal photos.
- Embeddings run locally (`embeddinggemma` on Ollama), so indexing and search add no API cost.

## 10. External systems

| System | Used for |
|---|---|
| **OpenRouter** (OpenAI-compatible) | `gpt-4.1-mini`: agents, supervisor, guardrail, Mem0 extraction, meal vision, eval judge |
| **Ollama** (local) | `embeddinggemma` embeddings for Pinecone, Mem0 and the Neo4j vector index |
| **Pinecone** | hybrid search and hosted reranking (`wellness-knowledge`); Mem0 vector store (`wellness-memory`) |
| **Neo4j AuraDB** | exercise knowledge graph: Cypher (fixed and LLM-generated) and the vector index |
| **Mem0** (open-source library) | memory extraction, deduplication and search |
| **MCP** (FastMCP, stdio) | booking server process, loaded with `langchain-mcp-adapters` |
| **Streamlit** (localhost:8501) | the web UI |

## 11. Human-in-the-loop boundary

**What needs a human:**

- **Booking and cancelling a class** are the only actions with effects outside the conversation, and both stop at an approval card.
  - Under the hood, LangGraph `interrupt()` pauses the graph, and the checkpointer keeps the pause even across a page refresh.
  - Nothing is written until the person clicks **Yes**. **Not now** leaves the database untouched.
- **Profile changes** promoted from chat (a new allergy or injury) are shown in the trace, and the person can remove them in **👤 Me**.
- **Memories** can be reviewed and deleted in **👤 Me → What Sattva remembers**.

**What Sattva does not do:**

- diagnose, prescribe, or replace a clinician; red-flag symptoms get an "urgent care" reply
- pay for, or confirm, anything without approval
- contact anyone (no email, SMS or notifications)
- change hard constraints silently; every change is visible and reversible

## 12. Setup and runbook

```bash
uv sync
cp .env.example .env                      # add keys
ollama pull embeddinggemma
uv run python scripts/seed_sqlite.py      # classes, 4 weeks of sessions, 3 people, 3 weeks of logs
uv run python scripts/ingest_pinecone.py  # recipes + guides → Pinecone (hybrid)
uv run python scripts/seed_neo4j.py       # exercise knowledge graph
uv run python scripts/seed_personas.py    # Mem0 memories for Priya, Marcus, Lena
uv run streamlit run ui/streamlit_app.py  # the app
uv run python scripts/ask.py --user marcus "My knee hurts when I squat"   # CLI with the live trace
uv run python -m evals.run --local        # evals
```

**Expected terminal output for one turn:**
```
👤 marcus: My knee hurts when I squat. What should I avoid?
🛡️  Guardrail: ok. Question about exercise and injury
🧠 Memory read: 4 Mem0 memories
🔀 Supervisor (hop 0) → coach. Knee pain question
      🤖 LLM call #3 in [coach] · openai/gpt-4.1-mini · 1.8s
🔧 find_graph_entities … ask_knowledge_graph (generated Cypher shown)
🔀 Supervisor (hop 1) → FINISH. …
💾 Memory write: 0 change(s)
🌿 Sattva replied · 21s · 9 LLM calls · logged to logs/traces.jsonl
```

## 13. Validation checklist

| Before running | After running |
|---|---|
| ✓ `.env` has OpenRouter, Pinecone and Neo4j keys | ✓ The app loads with the banner and three people |
| ✓ Ollama is running with `embeddinggemma` | ✓ ⚙️ System shows every service as connected |
| ✓ SQLite, Pinecone, Neo4j and Mem0 are seeded | ✓ A booking pauses for approval, and rejecting it changes nothing |
| ✓ `uv run pytest -m "not live"` passes (68 tests) | ✓ Meal plans show **✅ plan accepted** with no allergens |
| ✓ `uv run pytest -m live` passes (5 tests, needs the keys) | ✓ A knee question shows generated Cypher and a subgraph |
| | ✓ "Plan my week" shows the two parts running in parallel and then merged |
| | ✓ A chest-pain message stops at the guardrail |
| | ✓ A new conversation recalls a preference stated earlier |
| | ✓ 🎁 Wrapped shows the slides for each seeded person |

## 14. Failure modes

| Failure | Likely cause | Fix |
|---|---|---|
| "Sattva can't chat right now" | a key is missing (`MissingCredentials`) or a service is unreachable | fill in `.env` and restart Streamlit |
| Changes to `app/*.py` or `ui/theme.py` don't show up | Streamlit only reloads the main script | restart Streamlit |
| Searches return nothing | Ollama isn't running, or the embedding dimensions don't match the index | `ollama serve`; keep `EMBEDDING_DIMS=768`, matching the index |
| Neo4j errors on AuraDB | the database name is wrong | on AuraDB, `NEO4J_DATABASE` is the instance id |
| "I lost my train of thought" | a model or network hiccup ended the turn with no text | 🔁 Try again |
| A memory delete seems not to work | Pinecone deletes are eventually consistent | wait a few seconds and refresh |
| A turn is slow (over 30 seconds) | several LLM calls per turn, or `plan_week` | expected; the terminal shows progress |

## 15. Extension points

- **Wearables and health apps** (Apple Health, Garmin) to log sleep, steps and workouts automatically.
- **Reminders and nudges:** class reminders, "you're 40 g short on protein today".
- **Shareable Wrapped:** export the slides as images; compare with friends (opt-in).
- **Real accounts:** authentication, per-user data isolation, consent for memory.
- **More specialists:** mental wellbeing or a sleep coach, using the same supervisor pattern.
- **Smarter retrieval:** a larger recipe corpus, the LLM-extracted graph (`ingest_llm_graph.py`) compared with the curated one, and query rewriting.
- **Cost and latency:** cache repeated tool results, a cheaper router, streaming partial plans.
- **Deployment:** Postgres checkpointer, hosted MCP server, LangGraph Platform.

## 16. Current implementation boundary

```
UNDERSTAND (guardrail) → REMEMBER (Mem0 + profile) → ROUTE (supervisor)
   → ACT WITH GROUNDED TOOLS (MCP · RAG · GraphRAG · Cypher) → VALIDATE IN CODE
   → ASK A HUMAN BEFORE ANY BOOKING → REPLY + LEARN (save memory) → STOP
```

SattvaAI is a demo of agent patterns, not a medical product:

- **Its only real-world action** is a class booking, and that always waits for the person's approval.
- **Everything else** (plans, advice, logs, Wrapped) is shown for the person to read and decide on.
- **Safety-critical rules** live in code and in the profile, not just in prompts.
