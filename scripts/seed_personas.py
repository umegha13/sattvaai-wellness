"""Seed Mem0 long-term memories for the demo personas (needs Pinecone + Ollama; memory extraction runs on a local model by default).

    uv run python scripts/seed_personas.py [--reset]

Profiles/logs are seeded by seed_sqlite.py; this adds the *soft* memories Mem0 would have learned
from past conversations.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.memory import memory  # noqa: E402

PAST_CONVERSATIONS = {
    "priya": [
        "I'm training for the city half marathon in March, currently running 35 km a week.",
        "I love spicy food, especially Indian curries, but I really dislike mushrooms.",
        "Last month's meal plan had too many smoothies - I prefer to chew my breakfast.",
        "I prefer early morning workouts before work, ideally before 7:30.",
        "I had shin splints last year but they're fully healed now.",
    ],
    "marcus": [
        "I've been lifting for 8 years; my best squat was 180 kg before my knee started hurting.",
        "My left knee aches at the bottom of deep squats and on stairs - it started about 3 weeks ago.",
        "I hate burpees and any kind of jumping workouts.",
        "I meal-prep on Sundays and like eating the same lunch every weekday.",
        "I usually train in the evenings after 6pm.",
    ],
    "lena": [
        "I've tried to lose weight a few times; strict diets never stuck, I prefer gradual changes.",
        "I can't take ibuprofen - it gives me hives.",
        "My lower back gets sore after long days at my desk.",
        "I enjoy swimming and being in the water much more than gyms.",
        "I really don't like tofu but I'm happy to eat fish most days.",
    ],
}


def main(reset: bool) -> None:
    mem = memory()
    if not mem.enabled:
        sys.exit("Mem0 is disabled - set PINECONE_API_KEY (and an LLM key if MEMORY_LLM_PROVIDER is not ollama) in .env")
    for uid, lines in PAST_CONVERSATIONS.items():
        if reset:
            for m in mem.all(uid):
                mem.delete(m["id"])
        for line in lines:
            res = mem.add([{"role": "user", "content": line}], uid)
            print(f"[{uid}] {line[:60]}... -> {[r.get('memory') for r in res]}")
        print(f"[{uid}] total memories: {len(mem.all(uid))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete each persona's memories first")
    main(ap.parse_args().reset)
