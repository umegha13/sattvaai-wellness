import json

import pytest

from app import db
from app.memory import NullMemory
from app.nutrition import Item, MealPlan, calc, normalise_allergies, plan_allergen_violations, resolve_food, validate_plan
from app.rag import nutrition_filter


def _plan(items_by_meal):
    return MealPlan(days=[{"day": "Monday", "meals": [
        {"name": n, "items": [{"food": f, "grams": g} for f, g in items]} for n, items in items_by_meal.items()]}])


def test_calc_is_exact():
    r = calc([Item(food="chicken breast", grams=200), Item(food="white rice cooked", grams=150)])
    chicken, rice = resolve_food("chicken breast"), resolve_food("white rice cooked")
    assert r["totals"]["kcal"] == pytest.approx(chicken.kcal * 2 + rice.kcal * 1.5, abs=0.2)
    assert r["totals"]["protein_g"] == pytest.approx(chicken.protein_g * 2 + rice.protein_g * 1.5, abs=0.2)
    assert r["unknown_foods"] == []


def test_calc_flags_unknown_foods_and_allergens():
    r = calc([{"food": "peanut butter", "grams": 30}, {"food": "dragonfruit sorbet xyz", "grams": 50}])
    assert "peanuts" in r["allergens"]
    assert r["unknown_foods"] == ["dragonfruit sorbet xyz"]


def test_fuzzy_food_resolution():
    assert resolve_food("Rolled Oats").food == "rolled oats"
    assert resolve_food("chiken breast").food == "chicken breast"
    assert resolve_food("unicorn steak") is None


def test_allergy_aliases():
    assert normalise_allergies(["nuts", "Peanut", "lactose"]) >= {"tree nuts", "peanuts", "dairy"}


def test_validate_plan_catches_allergen_diet_dislike_and_kcal(seeded):
    priya = db.get_profile("priya")  # vegetarian, peanuts + tree nuts, dislikes mushrooms, 2100 kcal
    bad = _plan({"Breakfast": [("peanut butter", 40), ("whole wheat bread", 80)],
                 "Lunch": [("chicken breast", 150), ("mushrooms", 100)]})
    rep = validate_plan(bad, priya)
    text = " ".join(rep["errors"])
    assert not rep["ok"]
    assert "allergic" in text and "not vegetarian" in text and "dislike" in text and "kcal is outside" in text
    assert plan_allergen_violations(bad, priya)


def test_validate_plan_accepts_safe_plan(seeded):
    priya = db.get_profile("priya")
    good = _plan({"Breakfast": [("rolled oats", 100), ("soy milk", 300), ("banana", 120)],
                  "Lunch": [("lentils cooked", 300), ("brown rice cooked", 250), ("spinach", 80), ("olive oil", 15)],
                  "Dinner": [("tofu firm", 250), ("quinoa cooked", 250), ("broccoli", 150), ("olive oil", 15)],
                  "Snack": [("greek yogurt", 200), ("blueberries", 100), ("honey", 20)]})
    rep = validate_plan(good, priya, kcal_tolerance=10)  # ignore kcal; this checks constraints only
    assert rep["ok"], rep["errors"]


def test_nutrition_filter_from_profile(seeded):
    f = nutrition_filter(db.get_profile("priya"), "breakfast")
    assert set(f["allergens"]["$nin"]) == {"peanuts", "tree nuts"}
    assert set(f["diet"]["$in"]) == {"vegan", "vegetarian"}
    assert f["meal_type"] == {"$eq": "breakfast"}
    assert nutrition_filter(db.get_profile("marcus")).get("diet") is None


def test_allergy_filter_applies_with_empty_long_term_memory(seeded, monkeypatch):
    """Mem0 may miss 'allergic to peanuts'. The profile must still enforce it at retrieval time."""
    import app.tools.nutrition_tools as nt

    assert NullMemory().search("peanut allergy", "priya") == []  # nothing remembered
    captured = {}

    def fake_search(query, namespace, top_k, flt):
        captured["flt"] = flt
        return {"results": [], "before_rerank": [], "mode": "hybrid_rerank", "filter": flt}

    monkeypatch.setattr(nt, "search", fake_search)
    content, artifact = nt.search_recipes.func(user_id="priya", query="peanut butter toast", meal_type="breakfast")
    assert set(captured["flt"]["allergens"]["$nin"]) == {"peanuts", "tree nuts"}
    assert captured["flt"]["doc_type"] == {"$eq": "recipe"}
    assert artifact["kind"] == "rag"


def test_submit_meal_plan_rejects_allergen(seeded):
    from app.tools.nutrition_tools import submit_meal_plan

    plan = _plan({"Snack": [("peanuts", 50)]})
    content, artifact = submit_meal_plan.func(user_id="priya", plan=plan)
    assert json.loads(content)["accepted"] is False
    assert artifact["kind"] == "meal_plan" and not artifact["report"]["ok"]


def test_recipes_metadata_is_consistent():
    from app.nutrition import recipes

    rs = recipes()
    assert len(rs) == 32
    pb = next(r for r in rs if r["id"] == "r05")
    assert "peanuts" in pb["allergens"]
    assert all(r["macros"]["kcal"] > 0 for r in rs)


def test_standard_portions_convert_counts_to_grams():
    from app.nutrition import Item, calc

    assert Item.model_validate({"food": "egg", "count": 2}).grams == 100
    assert Item.model_validate({"food": "egg", "count": 2, "unit": "eggs"}).grams == 100
    assert Item.model_validate({"food": "egg", "count": 2, "grams": 45}).grams == 100  # count beats a guess
    assert Item.model_validate({"food": "whole wheat bread", "count": 2, "unit": "slices"}).grams == 64
    assert Item.model_validate({"food": "olive oil", "count": 1, "unit": "tablespoon"}).grams == 14
    assert Item.model_validate({"food": "garlic", "count": 2, "unit": "cloves"}).grams == 6
    # generic count words (what the vision model tends to say) mean the default portion
    assert Item.model_validate({"food": "egg", "count": 2, "unit": "whole"}).grams == 100
    assert Item.model_validate({"food": "egg", "count": 1, "unit": "large"}).grams == 50
    r = calc([{"food": "egg", "count": 2}, {"food": "whole wheat bread", "count": 1, "unit": "slice"}])
    assert 200 < r["totals"]["kcal"] < 240 and not r["unknown_foods"]


def test_portion_errors_are_helpful():
    import pytest

    from app.nutrition import Item

    with pytest.raises(ValueError, match="Use one of"):
        Item.model_validate({"food": "egg", "count": 1, "unit": "scoop"})
    with pytest.raises(ValueError, match="No standard portion"):
        Item.model_validate({"food": "tempeh", "count": 1})


def test_submit_meal_plan_checks_recipes_without_the_daily_target(seeded):
    import json

    from app.tools.nutrition_tools import submit_meal_plan

    def submit(food, kind):
        plan = {"days": [{"day": "Today", "meals": [{"name": "Dinner", "items": [{"food": food, "grams": 150}]}]}]}
        out = submit_meal_plan.invoke({"type": "tool_call", "id": "1", "name": "submit_meal_plan",
                                       "args": {"user_id": "priya", "plan": plan, "kind": kind}})
        return json.loads(out.content)

    assert submit("tofu firm", "recipe")["accepted"]            # one recipe isn't a whole day
    assert not submit("tofu firm", "day_plan")["accepted"]      # ...but as a day it misses 2100 kcal
    assert not submit("chicken breast", "recipe")["accepted"]   # priya is vegetarian



def test_photo_items_fall_back_to_grams_for_odd_units():
    from app.nutrition import Item
    from app.vision import PhotoItem, _grams

    assert Item.model_validate({"food": "egg", "count": 2, "unit": "fried egg"}).grams == 100
    assert _grams(PhotoItem(food="egg", grams=90, count=2, unit="scoop"), "egg") == 90  # bad unit -> grams
    assert _grams(PhotoItem(food="egg", grams=90, count=2), "egg") == 100  # count converts
    assert _grams(PhotoItem(food="chicken breast", grams=150), "chicken breast") == 150
