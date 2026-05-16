from __future__ import annotations

from photo_agent.storage import Storage


def save_feedback(
    photo_id: str,
    selected_version: str,
    feedback_text: str,
    selected_operations: dict[str, float] | None = None,
) -> dict:
    return Storage().save_feedback(
        photo_id,
        selected_version,
        feedback_text,
        selected_operations=selected_operations,
    ).model_dump()
