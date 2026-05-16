from __future__ import annotations

from photo_agent.storage import Storage


def load_preference() -> dict:
    return Storage().load_preference().model_dump()
