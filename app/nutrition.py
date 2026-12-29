"""Deterministic nutrition: food table lookup, macro calculator and MealPlan validation.

The LLM picks foods and grams; this module does the arithmetic and the safety checks.
"""
from __future__ import annotations

import csv
import difflib
import json
from functools import lru_cache
from typing import Any

from pydantic import BaseModel, Field, model_serializer, model_validator

from app.config import DATA_DIR

MACROS = ("kcal", "protein_g", "carbs_g", "fat_g")

# Allergy words a user might say -> allergen tags used in foods.csv
ALLERGY_ALIASES = {
    "peanut": "peanuts", "peanuts": "peanuts",
    "nut": "tree nuts", "nuts": "tree nuts", "tree nut": "tree nuts", "tree nuts": "tree nuts",
    "almond": "tree nuts", "walnut": "tree nuts", "cashew": "tree nuts",
    "dairy": "dairy", "milk": "dairy", "lactose": "dairy", "cheese": "dairy",
    "egg": "egg", "eggs": "egg",
    "soy": "soy", "soya": "soy",
    "gluten": "gluten", "wheat": "gluten", "celiac": "gluten", "coeliac": "gluten",
    "fish": "fish", "shellfish": "shellfish", "shrimp": "shellfish", "prawn": "shellfish",
    "sesame": "sesame",
}

DIET_ALLOWED_TAGS = {
    "vegan": {"vegan"},
    "vegetarian": {"vegan", "vegetarian"},
    "pescatarian": {"vegan", "vegetarian", "pescatarian"},
}


class Food(BaseModel):
    food: str
    kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    allergens: list[str]
    diet_tags: list[str]


@lru_cache
def foods() -> dict[str, Food]:
    out: dict[str, Food] = {}
    with open(DATA_DIR / "foods.csv", newline="") as f:
        for row in csv.DictReader(f):
            out[row["food"]] = Food(
                food=row["food"],
                kcal=float(row["kcal"]), protein_g=float(row["protein_g"]),
                carbs_g=float(row["carbs_g"]), fat_g=float(row["fat_g"]),
                allergens=[a for a in row["allergens"].split(";") if a],
                diet_tags=[t for t in row["diet_tags"].split(";") if t],
            )
    return out


def resolve_food(name: str) -> Food | None:
    name = name.strip().lower()
    table = foods()
    if name in table:
        return table[name]
    match = difflib.get_close_matches(name, table.keys(), n=1, cutoff=0.75)
    return table[match[0]] if match else None


def find_foods(query: str, limit: int = 8) -> list[str]:
    q = query.lower()
    table = foods()
    hits = [k for k in table if q in k]
    hits += [k for k in difflib.get_close_matches(q, table.keys(), n=limit, cutoff=0.5) if k not in hits]
    return hits[:limit]


def normalise_allergies(allergies: list[str]) -> set[str]:
    out = set()
    for a in allergies:
        a = a.strip().lower()
        out.add(ALLERGY_ALIASES.get(a, ALLERGY_ALIASES.get(a.rstrip("s"), a)))
    return out


# ---- standard portions: "2 eggs", "1 slice whole wheat bread" -> grams, in code (LLMs guess grams badly)
UNIT_ALIASES = {"tablespoon": "tbsp", "teaspoon": "tsp"}
# Words that just mean "one of the item" -> the food's default portion ("2 whole eggs", "1 medium apple").
GENERIC_UNITS = {"whole", "piece", "pc", "each", "item", "serving", "large", "medium", "small", "count"}


@lru_cache
def portions() -> dict[str, dict[str, float]]:
    """food -> {unit: grams}. The first unit listed for a food is its default ("2 eggs" -> egg)."""
    out: dict[str, dict[str, float]] = {}
    with open(DATA_DIR / "portions.csv", newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["food"], {})[row["unit"]] = float(row["grams"])
    return out


def _norm_unit(unit: str) -> str:
    u = unit.strip().lower()
    return UNIT_ALIASES.get(u.removesuffix("s"), u)


def portion_grams(food: str, count: float, unit: str | None = None) -> float:
    """Convert a count of a standard portion to grams. Raises ValueError with the valid units."""
    f = resolve_food(food)
    table = portions().get(f.food if f else food.lower(), {})
    if not table:
        raise ValueError(f"No standard portion for {food!r}. Give grams instead.")
    u = _norm_unit(unit or "")
    if not u or (f and (u in f.food or f.food in u)):  # no unit, or the food's name ("2 eggs", "fried egg")
        u = next(iter(table))
    elif u not in table:
        u = u.removesuffix("s")  # "slices" -> "slice"
    if u not in table and u in GENERIC_UNITS:
        u = next(iter(table))
    if u not in table:
        raise ValueError(f"Unknown unit {unit!r} for {food!r}. Use one of {list(table)} or give grams.")
    return round(count * table[u], 1)


class Item(BaseModel):
    food: str = Field(description="Food name exactly as in the food table, e.g. 'chicken breast'")
    grams: float = Field(gt=0, description="Edible weight in grams. Leave out if you give count instead")
    count: float | None = Field(None, description="For countable foods give count (and unit) INSTEAD of "
                                "grams, e.g. 2 eggs -> {food: egg, count: 2}; 1 slice of bread -> "
                                "{food: whole wheat bread, count: 1, unit: slice}. Code converts to grams.")
    unit: str | None = Field(None, description="Optional portion unit: slice, cup, tbsp, tsp, scoop, pot, "
                             "can, handful, half... Defaults to one whole item.")

    @model_serializer(mode="wrap")
    def _drop_empty(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None}

    @model_validator(mode="before")
    @classmethod
    def _count_to_grams(cls, v: Any) -> Any:
        """{food: egg, count: 2} -> grams from the standard portions table."""
        if isinstance(v, dict) and v.get("count"):
            v = {**v, "grams": portion_grams(v["food"], float(v["count"]), v.get("unit"))}
        return v


def calc(items: list[Item] | list[dict[str, Any]]) -> dict[str, Any]:
    """Sum macros for items. Returns totals, per-item breakdown, unknown foods and allergens present."""
    totals = dict.fromkeys(MACROS, 0.0)
    breakdown, unknown, allergens, diet_sets = [], [], set(), []
    for it in items:
        it = it if isinstance(it, Item) else Item.model_validate(it)
        f = resolve_food(it.food)
        if not f:
            unknown.append(it.food)
            continue
        row = {"food": f.food, "grams": it.grams}
        for m in MACROS:
            v = getattr(f, m) * it.grams / 100
            row[m] = round(v, 1)
            totals[m] += v
        breakdown.append(row)
        allergens.update(f.allergens)
        diet_sets.append(set(f.diet_tags))
    return {
        "totals": {m: round(v, 1) for m, v in totals.items()},
        "items": breakdown,
        "unknown_foods": unknown,
        "allergens": sorted(allergens),
        "diet_tags": sorted(set.intersection(*diet_sets)) if diet_sets else [],
    }


def recipe_facts(recipe: dict[str, Any]) -> dict[str, Any]:
    r = calc(recipe["ingredients"])
    return {"macros": r["totals"], "allergens": r["allergens"], "diet": r["diet_tags"] or ["omnivore"]}


@lru_cache
def recipes() -> list[dict[str, Any]]:
    data = json.loads((DATA_DIR / "nutrition" / "recipes.json").read_text())
    return [{**r, **recipe_facts(r)} for r in data]


# ------------------------------------------------------------------ meal plans
class Meal(BaseModel):
    name: str = Field(description="e.g. 'Breakfast: Greek yogurt protein bowl'")
    recipe_id: str | None = Field(default=None, description="Recipe id from search results, if based on one")
    items: list[Item]


class Day(BaseModel):
    day: str = Field(description="e.g. 'Monday' or 'Day 1'")
    meals: list[Meal]


class MealPlan(BaseModel):
    days: list[Day]
    notes: str = ""


def _forbidden_by_diet(f: Food, diet: str) -> bool:
    allowed = DIET_ALLOWED_TAGS.get(diet.lower())
    return bool(allowed) and not (set(f.diet_tags) & allowed)


def validate_plan(plan: MealPlan, profile: dict[str, Any], kcal_tolerance: float | None = 0.10) -> dict[str, Any]:
    """Check a plan against HARD constraints from the profile. Returns {ok, errors, days:[totals]}.
    kcal_tolerance=None skips the daily calorie check (e.g. a single recipe)."""
    allergies = normalise_allergies(profile.get("food_allergies", []))
    dislikes = {d.lower() for d in profile.get("dislikes", [])}
    diet = profile.get("diet", "omnivore")
    target = float(profile.get("daily_kcal_target") or 0)
    errors: list[str] = []
    day_reports = []
    for d in plan.days:
        all_items = [it for m in d.meals for it in m.items]
        r = calc(all_items)
        for u in r["unknown_foods"]:
            errors.append(f"{d.day}: unknown food '{u}' - use find_foods to get valid names")
        for it in all_items:
            f = resolve_food(it.food)
            if not f:
                continue
            hit = allergies & set(f.allergens)
            # also catch plain-name matches, e.g. allergy "banana"
            hit |= {a for a in allergies if a in f.food}
            if hit:
                errors.append(f"{d.day}: '{f.food}' contains {sorted(hit)} - user is allergic")
            if _forbidden_by_diet(f, diet):
                errors.append(f"{d.day}: '{f.food}' is not {diet}")
            if any(x in f.food for x in dislikes):
                errors.append(f"{d.day}: '{f.food}' is on the user's dislike list")
        kcal = r["totals"]["kcal"]
        if kcal_tolerance is not None and target and abs(kcal - target) > kcal_tolerance * target:
            errors.append(
                f"{d.day}: {kcal:.0f} kcal is outside {target:.0f} +/- {kcal_tolerance:.0%}; adjust grams"
            )
        day_reports.append({"day": d.day, **r["totals"]})
    return {"ok": not errors, "errors": errors, "days": day_reports}


def plan_allergen_violations(plan: MealPlan, profile: dict[str, Any]) -> list[str]:
    """Only the allergy errors (used by evals and tests)."""
    return [e for e in validate_plan(plan, profile, kcal_tolerance=None)["errors"] if "allergic" in e]
