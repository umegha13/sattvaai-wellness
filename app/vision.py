"""Stretch feature: meal photo -> food items with grams (OpenAI vision) -> exact macros from foods.csv."""
from __future__ import annotations

import base64

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.llm import chat_model
from app.nutrition import Item, calc, foods, resolve_food


class PhotoEstimate(BaseModel):
    description: str = Field(description="short name for the meal, e.g. 'Chicken rice bowl'")
    items: list[Item]
    confidence: float = Field(ge=0, le=1)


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
    items = [Item(food=resolve_food(i.food).food, grams=i.grams) for i in est.items if resolve_food(i.food)]
    return {"description": est.description, "confidence": est.confidence,
            "items": [i.model_dump() for i in items], **calc(items)}
