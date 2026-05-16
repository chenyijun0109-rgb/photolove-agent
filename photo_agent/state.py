from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    photo_id: str
    image_path: str
    user_note: str
    text_model: str
    vision_model: str
    analysis: dict[str, Any]
    preference: dict[str, Any]
    edit_plans: list[dict[str, Any]]
    output_versions: list[dict[str, Any]]
    evaluation: dict[str, Any]
    errors: list[str]
