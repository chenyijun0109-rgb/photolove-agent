from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class Photo(BaseModel):
    id: str = Field(default_factory=lambda: new_id("photo"))
    original_path: str
    user_note: str = ""
    created_at: str = Field(default_factory=now_iso)


class PreferenceProfile(BaseModel):
    profile_id: str = "girlfriend_default"
    overall_style: str = "自然清透"
    retouch_strength: str = "中等偏轻"
    skin_preference: str = "亮一点但保留真实肤质"
    face_preference: str = "不要明显改变脸型"
    color_preference: str = "干净、柔和、轻微暖色"
    taboo_rules: list[str] = Field(
        default_factory=lambda: ["不要网红脸", "不要过度磨皮", "不要修得不像本人"]
    )
    operation_preferences: dict[str, float] = Field(default_factory=dict)
    feedback_count: int = 0
    feedback_summary: str = ""
    updated_at: str = Field(default_factory=now_iso)


class EditPlan(BaseModel):
    name: str
    description: str
    operations: dict[str, float]


class EditVersion(BaseModel):
    id: str = Field(default_factory=lambda: new_id("edit"))
    photo_id: str
    name: str
    description: str
    output_path: str
    operations: dict[str, float]


class Feedback(BaseModel):
    id: str = Field(default_factory=lambda: new_id("feedback"))
    photo_id: str
    selected_version: str
    feedback_text: str = ""
    selected_operations: dict[str, float] = Field(default_factory=dict)
    created_at: str = Field(default_factory=now_iso)
    preference_update: dict[str, Any] = Field(default_factory=dict)


class UploadedFileLike:
    name: str

    def getbuffer(self) -> memoryview:
        raise NotImplementedError
