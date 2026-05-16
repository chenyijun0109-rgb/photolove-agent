from __future__ import annotations

import json
import re
from typing import Any

import ollama


def chat_text(model: str, prompt: str) -> str:
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


def chat_vision(model: str, prompt: str, image_path: str) -> str:
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt, "images": [image_path]}],
    )
    return response["message"]["content"]


def parse_json_object(text: str, fallback: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else fallback
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return fallback
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else fallback
    except json.JSONDecodeError:
        return fallback
