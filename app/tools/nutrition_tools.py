"""Meal-planner tools: Pinecone RAG search, food lookup, macro calculator and validated plan submission."""
from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import tool

from app import db
from app.config import NS_RECIPES
from app.nutrition import Item, MealPlan, calc, find_foods as _find_foods, normalise_allergies, validate_plan
from app.rag import nutrition_filter, search
from app.tools.profile import UserId


@tool(response_format="content_and_artifact")
def search_recipes(
    user_id: UserId,
    query: str,
    meal_type: Literal["breakfast", "lunch", "dinner", "snack"] | None = None,
    include_guides: bool = False,
):
    """Search the recipe & nutrition-guide knowledge base (Pinecone, hybrid search + rerank).
    The user's allergies and diet are applied automatically as metadata filters.
    Set include_guides=True for nutrition advice articles instead of recipes."""
    profile = db.get_profile(user_id)
    flt = nutrition_filter(None if include_guides else profile, meal_type)
    flt["doc_type"] = {"$eq": "guide" if include_guides else "recipe"}
    res = search(query, namespace=NS_RECIPES, top_k=5, flt=flt)
    content = "\n\n".join(
        f"[{h['id']}] {h['metadata'].get('title')}\n{h['text']}" for h in res["results"]
    ) or "No matching documents."
    if not include_guides:  # tell the model what was filtered, so it can explain missing results
        allergies = ", ".join(sorted(normalise_allergies(profile.get("food_allergies", [])))) or "none"
        content = (f"(Only recipes that suit diet '{profile.get('diet') or 'omnivore'}' and avoid allergens "
                   f"[{allergies}] are included.)\n\n" + content)
    return content, {"kind": "rag", **res}


@tool
def find_foods(query: str) -> str:
    """Look up valid food names in the nutrition table (needed for nutrition_calc / plans / logging),
    with their standard portions (e.g. egg: 1 egg = 50 g) so you can pass count instead of grams."""
    from app.nutrition import portions

    return json.dumps([{"food": f, "portions_g": portions().get(f, {})} for f in _find_foods(query)])


@tool
def nutrition_calc(items: list[Item] | None = None, ingredients: list[Item] | None = None) -> str:
    """Exact calories, protein, carbs and fat for a list of {food, grams} or {food, count, unit}.
    Use this instead of mental math. For countable foods pass count (2 eggs -> {food: egg, count: 2})
    and code converts with standard portions. Unknown foods are listed so you can fix them with find_foods."""
    return json.dumps(calc([*(items or []), *(ingredients or [])]))


@tool(response_format="content_and_artifact")
def submit_meal_plan(user_id: UserId, plan: MealPlan, kind: Literal["day_plan", "recipe"] = "day_plan"):
    """Validate a meal plan or a single recipe against the user's allergies, diet and dislikes
    (and, for day plans, the daily calorie target) before showing it. Use one Day named "Today"
    for a single day or recipe. If it returns errors, fix them and submit again."""
    report = validate_plan(plan, db.get_profile(user_id), kcal_tolerance=0.10 if kind == "day_plan" else None)
    artifact = {"kind": "meal_plan", "plan": plan.model_dump(), "report": report}
    if report["ok"]:
        return json.dumps({"accepted": True, "daily_totals": report["days"]}), artifact
    return json.dumps({"accepted": False, "errors": report["errors"][:15]}), artifact


MEAL_TOOLS = [search_recipes, find_foods, nutrition_calc, submit_meal_plan]
