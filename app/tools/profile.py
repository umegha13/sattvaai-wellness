"""Profile (hard constraints) + tracking tools. user_id is injected from graph state, never chosen by the LLM."""
from __future__ import annotations

import json
from typing import Annotated, Literal

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from app import db
from app.nutrition import Item, calc

UserId = Annotated[str, InjectedState("user_id")]


@tool
def get_profile(user_id: UserId) -> str:
    """Get the user's profile: goals, diet, food & drug allergies, current injuries, equipment, targets."""
    return json.dumps(db.get_profile(user_id))


@tool
def update_profile(
    user_id: UserId,
    food_allergies: list[str] | None = None,
    drug_allergies: list[str] | None = None,
    current_injuries: list[str] | None = None,
    equipment: list[str] | None = None,
    goals: list[str] | None = None,
    dislikes: list[str] | None = None,
    diet: Literal["omnivore", "vegetarian", "vegan", "pescatarian"] | None = None,
    fitness_level: Literal["beginner", "intermediate", "advanced"] | None = None,
    daily_kcal_target: int | None = None,
    daily_protein_target_g: int | None = None,
) -> str:
    """Add facts the user explicitly states about themselves. List fields are ADDED to (never removed)."""
    changes = {k: v for k, v in locals().items() if k != "user_id" and v is not None}
    return json.dumps(db.update_profile(user_id, changes))


@tool
def log_meal(user_id: UserId, description: str, items: list[Item]) -> str:
    """Log a meal the user ATE. items = foods with grams, or for countable foods {food, count, unit}
    (e.g. 2 eggs -> {food: egg, count: 2}; a slice of toast -> {food: whole wheat bread, count: 1,
    unit: slice}) so code converts with standard portions. Use find_foods for valid names.
    Macros are computed from the food table, not estimated by you."""
    r = calc(items)
    meal_id = db.log_meal(user_id, description, [i.model_dump() for i in items], r["totals"])
    return json.dumps({"logged_meal_id": meal_id, **r})


@tool
def log_workout(user_id: UserId, workout_type: str, minutes: int, notes: str = "") -> str:
    """Log a completed workout (e.g. 'running', 'strength', 'yoga') with duration in minutes."""
    return json.dumps({"logged_workout_id": db.log_workout(user_id, workout_type, minutes, notes)})


@tool
def log_metric(user_id: UserId, kind: Literal["weight_kg", "sleep_h", "mood_1_5", "water_l"], value: float) -> str:
    """Log a body/wellbeing metric: weight_kg, sleep_h, mood_1_5 or water_l."""
    return json.dumps({"logged_metric_id": db.log_metric(user_id, kind, value)})


@tool
def get_progress(user_id: UserId, days: int = 7) -> str:
    """Summary of the last N days: avg calories/protein vs targets, workouts, weight trend, sleep."""
    return json.dumps(db.progress_summary(user_id, days))


PROFILE_TOOLS = [get_profile, update_profile]
TRACKING_TOOLS = [log_meal, log_workout, log_metric, get_progress]
