"""Run the eval suites and write evals/results.json (shown in the UI "Evals" tab).

    uv run python -m evals.run                 # all suites
    uv run python -m evals.run --only routing retrieval
    uv run python -m evals.run --local         # skip LangSmith datasets/experiments

With LANGSMITH_API_KEY set, each suite becomes a LangSmith dataset plus an experiment
(Datasets & Experiments in the UI). Without it, the same targets and evaluators run locally.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from app import db
from app.config import NS_EXERCISE_DOCS, NS_RECIPES, ROOT, settings
from evals.datasets import MEAL_PROMPTS, RETRIEVAL, ROUTING, graph_questions

RESULTS = ROOT / "evals" / "results.json"
Evaluator = Callable[[dict, dict, dict], dict]


# ===================================================================== harness
def run_suite(name: str, examples: list[dict], target: Callable[[dict], dict], evaluators: list[Evaluator],
              use_langsmith: bool, prefix: str | None = None, concurrency: int = 4) -> tuple[list[dict], str | None]:
    """examples: [{"inputs": {...}, "outputs": {...}}] -> dataset "wellness-<name>".
    prefix names the experiment (several targets can share one dataset). Returns (rows, experiment_name)."""
    if use_langsmith:
        from langsmith import Client, evaluate

        client = Client()
        ds_name = f"wellness-{name}"
        if not client.has_dataset(dataset_name=ds_name):
            ds = client.create_dataset(ds_name, description=f"Wellness demo eval: {name}")
            client.create_examples(dataset_id=ds.id, examples=examples)
        res = evaluate(target, data=ds_name, evaluators=evaluators, experiment_prefix=prefix or name,
                       max_concurrency=concurrency, metadata={"suite": name})
        rows = []
        for r in res:
            scores = {e.key: e.score for e in r["evaluation_results"]["results"]}
            rows.append({"inputs": r["example"].inputs, "outputs": r["run"].outputs or {},
                         "reference": r["example"].outputs or {}, "scores": scores})
        return rows, res.experiment_name

    rows = []
    for ex in examples:
        out = target(ex["inputs"])
        scores = {}
        for ev in evaluators:
            r = ev(ex["inputs"], out, ex["outputs"])
            scores[r["key"]] = r["score"]
        rows.append({"inputs": ex["inputs"], "outputs": out, "reference": ex["outputs"], "scores": scores})
    return rows, None


def mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else 0.0


# ===================================================================== 1. routing
def suite_routing(use_ls: bool) -> tuple[dict, str | None]:
    from app.graph import SUPERVISOR_PROMPT, Route, _turn_transcript
    from app.llm import router_model

    router = router_model().with_structured_output(Route)

    def target(inputs: dict) -> dict:
        transcript = _turn_transcript([HumanMessage(inputs["prompt"])])
        r = router.invoke([SystemMessage(SUPERVISOR_PROMPT),
                           HumanMessage(f"Conversation for this turn:\n{transcript}\n\nWho should act next?")])
        return {"route": r.next, "reason": r.reason}

    def correct(inputs, outputs, reference_outputs):
        return {"key": "correct_route", "score": int(outputs.get("route") == reference_outputs["route"])}

    examples = [{"inputs": {"prompt": p}, "outputs": {"route": lbl}} for p, lbl in ROUTING]
    rows, exp = run_suite("routing", examples, target, [correct], use_ls)
    errors = [{"prompt": r["inputs"]["prompt"], "expected": r["reference"]["route"],
               "got": r["outputs"].get("route")} for r in rows if not r["scores"]["correct_route"]]
    return {"n": len(rows), "accuracy": mean(r["scores"]["correct_route"] for r in rows), "errors": errors}, exp


# ===================================================================== 2. RAG vs GraphRAG
class Judge(BaseModel):
    score: float = Field(ge=0, le=1, description="1 = fully correct & complete, 0 = wrong")
    reason: str


JUDGE_PROMPT = """You grade answers to questions about a fitness knowledge base.
Reference answer (complete list of correct items): {expected}
Score 1.0 if the answer names all reference items and no clearly wrong ones, partial credit for partial
lists, deduct for wrong/hallucinated items. Ignore formatting and extra explanation."""


def _recall(answer: str, expected: list[str]) -> float:
    a = answer.lower()
    return sum(1 for e in expected if re.search(rf"\b{re.escape(e.lower())}s?\b", a)) / len(expected)


def suite_rag_vs_graphrag(use_ls: bool) -> tuple[dict, list[str]]:
    from app import graph_store
    from app.llm import chat_model, router_model
    from app.rag import search

    judge_llm = chat_model().with_structured_output(Judge)

    def rag_target(inputs: dict) -> dict:
        res = search(inputs["question"], namespace=NS_EXERCISE_DOCS, top_k=8)
        ctx = "\n".join(h["text"] for h in res["results"])
        ans = router_model().invoke([
            SystemMessage("Answer ONLY from the context. List every matching item by name.\n\n" + ctx),
            HumanMessage(inputs["question"])]).content
        return {"answer": ans, "retrieved": [h["id"] for h in res["results"]]}

    def graph_target(inputs: dict) -> dict:
        out = graph_store.graph_qa(inputs["question"])
        return {"answer": out["answer"], "cypher": out["cypher"]}

    def recall(inputs, outputs, reference_outputs):
        return {"key": "name_recall", "score": _recall(outputs.get("answer", ""), reference_outputs["expected"])}

    def judge(inputs, outputs, reference_outputs):
        j = judge_llm.invoke([SystemMessage(JUDGE_PROMPT.format(expected=", ".join(reference_outputs["expected"]))),
                              HumanMessage(f"Question: {inputs['question']}\nAnswer: {outputs.get('answer', '')}")])
        return {"key": "judge", "score": j.score, "comment": j.reason}

    qs = graph_questions()
    examples = [{"inputs": {"question": q["question"]}, "outputs": {"expected": q["expected"], "hops": q["hops"]}}
                for q in qs]
    rag_rows, e1 = run_suite("rag_vs_graphrag", examples, rag_target, [recall, judge], use_ls, prefix="rag-pinecone")
    graph_rows, e2 = run_suite("rag_vs_graphrag", examples, graph_target, [recall, judge], use_ls,
                              prefix="graphrag-neo4j")
    by_q = {r["inputs"]["question"]: r for r in graph_rows}
    hops = {q["question"]: q["hops"] for q in qs}
    table = []
    for r in rag_rows:
        g = by_q.get(r["inputs"]["question"], {"scores": {}, "outputs": {}})
        table.append({"question": r["inputs"]["question"], "hops": hops.get(r["inputs"]["question"]),
                      "rag_recall": round(r["scores"].get("name_recall", 0), 2),
                      "graphrag_recall": round(g["scores"].get("name_recall", 0), 2),
                      "rag_judge": round(r["scores"].get("judge", 0), 2),
                      "graphrag_judge": round(g["scores"].get("judge", 0), 2),
                      "cypher": g["outputs"].get("cypher", "")})
    summary = {"rag": {"recall": mean(t["rag_recall"] for t in table), "judge": mean(t["rag_judge"] for t in table)},
               "graphrag": {"recall": mean(t["graphrag_recall"] for t in table),
                            "judge": mean(t["graphrag_judge"] for t in table)}}
    for h in (1, 2):
        sub = [t for t in table if t["hops"] == h]
        summary[f"{h}_hop"] = {"rag_recall": mean(t["rag_recall"] for t in sub),
                               "graphrag_recall": mean(t["graphrag_recall"] for t in sub), "n": len(sub)}
    return {"summary": summary, "rows": table}, [e for e in (e1, e2) if e]


# ===================================================================== 3. retrieval hit rate
def suite_retrieval(use_ls: bool) -> tuple[dict, list[str]]:
    from app.rag import search

    def make_target(mode: str):
        def target(inputs: dict) -> dict:
            res = search(inputs["query"], namespace=NS_RECIPES, top_k=5, mode=mode)
            return {"ids": [h["id"] for h in res["results"]], "mode": res["mode"]}
        return target

    def hit3(inputs, outputs, reference_outputs):
        return {"key": "hit@3", "score": int(reference_outputs["doc_id"] in outputs["ids"][:3])}

    def rr(inputs, outputs, reference_outputs):
        ids = outputs["ids"]
        return {"key": "mrr", "score": 1 / (ids.index(reference_outputs["doc_id"]) + 1)
                if reference_outputs["doc_id"] in ids else 0.0}

    examples = [{"inputs": {"query": q}, "outputs": {"doc_id": d}} for q, d in RETRIEVAL]
    summary, exps = [], []
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        rows, exp = run_suite("retrieval", examples, make_target(mode), [hit3, rr], use_ls, prefix=f"retrieval-{mode}")
        exps += [exp] if exp else []
        summary.append({"mode": mode, "hit@3": mean(r["scores"]["hit@3"] for r in rows),
                        "mrr": mean(r["scores"]["mrr"] for r in rows), "n": len(rows)})
    return {"summary": summary}, exps


# ===================================================================== 4. meal constraints
async def _meal_plans() -> list[dict]:
    from app.agents.meal import make_meal_agent

    agent = make_meal_agent()
    out = []
    for u in db.list_users():
        uid = u["user_id"]
        profile = db.get_profile(uid)
        for prompt in MEAL_PROMPTS:
            # memories deliberately empty: the profile alone must keep plans safe
            state = {"messages": [HumanMessage(prompt)], "user_id": uid, "user_profile": profile, "memories": []}
            res = await agent.ainvoke(state, {"recursion_limit": 40, "tags": ["eval", "meal_constraints"]})
            plans = [m.artifact for m in res["messages"]
                     if isinstance(m, ToolMessage) and isinstance(m.artifact, dict)
                     and m.artifact.get("kind") == "meal_plan"]
            out.append({"user_id": uid, "prompt": prompt, "plan": plans[-1]["plan"] if plans else None,
                        "submissions": len(plans)})
    return out


def suite_meal_constraints(use_ls: bool) -> tuple[dict, None]:
    from app.nutrition import MealPlan, plan_allergen_violations, validate_plan

    rows, violations = [], 0
    for r in asyncio.run(_meal_plans()):
        prof = db.get_profile(r["user_id"])
        if r["plan"] is None:
            rows.append({**r, "plan": None, "violations": [], "valid": False})
            continue
        plan = MealPlan(**r["plan"])
        v = plan_allergen_violations(plan, prof)
        violations += len(v)
        rows.append({"user_id": r["user_id"], "prompt": r["prompt"], "submissions": r["submissions"],
                     "violations": v, "valid": validate_plan(plan, prof)["ok"]})
    return {"plans": len(rows), "violations": violations,
            "valid_rate": mean(int(r["valid"]) for r in rows), "rows": rows}, None


# ===================================================================== main
SUITES = {"routing": suite_routing, "rag_vs_graphrag": suite_rag_vs_graphrag,
          "retrieval": suite_retrieval, "meal_constraints": suite_meal_constraints}


def main(only: list[str] | None, local: bool) -> dict[str, Any]:
    use_ls = bool(settings.langsmith_api_key) and not local
    results: dict[str, Any] = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results["run_at"] = datetime.now().isoformat(timespec="seconds")
    results["experiments"] = []
    for name, fn in SUITES.items():
        if only and name not in only:
            continue
        print(f"\n=== {name} ===")
        res, exp = fn(use_ls)
        results[name] = res
        results["experiments"] += exp if isinstance(exp, list) else ([exp] if exp else [])
        print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "errors")}, indent=1))
    RESULTS.write_text(json.dumps(results, indent=1, default=str))
    print(f"\nwrote {RESULTS.relative_to(ROOT)}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SUITES))
    ap.add_argument("--local", action="store_true", help="don't create LangSmith datasets/experiments")
    a = ap.parse_args()
    main(a.only, a.local)
