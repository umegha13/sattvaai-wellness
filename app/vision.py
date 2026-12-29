"""Stretch feature: meal photo -> food items with grams (OpenAI vision) -> exact macros from foods.csv."""
from __future__ import annotations

import base64

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.llm import chat_model
from app.nutrition import Item, calc, foods, portion_grams, resolve_food


class PhotoItem(BaseModel):
    """Loose version of Item: a unit the portions table doesn't know must not sink the whole photo."""
    food: str = Field(description="Food name exactly as in the food table")
    grams: float = Field(gt=0, description="Estimated edible weight in grams")
    count: float | None = Field(None, description="Optional count for countable foods, e.g. 2 for two eggs")
    unit: str | None = Field(None, description="Optional portion unit: slice, cup, tbsp, scoop...")


class PhotoEstimate(BaseModel):
    description: str = Field(description="short name for the meal, e.g. 'Chicken rice bowl'")
    items: list[PhotoItem]
    confidence: float = Field(ge=0, le=1)


def _grams(i: PhotoItem, food: str) -> float:
    """Prefer the standard portion when the count converts; otherwise keep the model's grams estimate."""
    if i.count:
        try:
            return portion_grams(food, i.count, i.unit)
        except ValueError:
            pass
    return i.grams


def estimate_meal(image_bytes: bytes, mime: str = "image/jpeg") -> dict:
    b64 = base64.b64encode(image_bytes).decode()
    names = ", ".join(foods().keys())
    est: PhotoEstimate = chat_model().with_structured_output(PhotoEstimate).invoke([
        SystemMessage("Identify the foods in this meal photo and estimate edible grams for each. "
                      f"Use ONLY these food names (closest match): {names}."),
        HumanMessage(content=[
            {"type": "text", "text": "Estimate this meal."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]),
    ])
    items = [Item(food=f.food, grams=_grams(i, f.food))
             for i in est.items if (f := resolve_food(i.food))]
    return {"description": est.description, "confidence": est.confidence,
            "items": [i.model_dump() for i in items], **calc(items)}
