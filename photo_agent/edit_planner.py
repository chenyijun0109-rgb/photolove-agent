from __future__ import annotations

from photo_agent.ollama_client import chat_text, parse_json_object


PLAN_PROMPT = """
你是 PhotoLove Agent 的修图方案 Agent。

请根据照片分析和审美偏好，生成 3 个修图版本。

要求：
1. 只输出 JSON，不要输出 Markdown。
2. plans 是数组，长度必须为 3。
3. 每个 plan 包含 name、description、operations。
4. operations 只能包含这些数字字段：
   brightness, contrast, saturation, warmth, skin_smoothing, sharpen, vignette,
   face_slimming, chin_refine, eye_brighten, lip_tint, face_softening
5. 参数范围：
   brightness/contrast/saturation/warmth: 0.85 到 1.20
   skin_smoothing/sharpen/vignette: 0.0 到 0.5
   face_slimming/chin_refine/eye_brighten/lip_tint/face_softening: 0.0 到 0.5
6. 风格需要分别偏向：自然清透、温柔氛围、朋友圈精修。
7. 女生自拍修图常见关注点包括：脸型更顺、双下巴弱化、眼神更亮、唇色更有气色、皮肤更干净。
8. 不要明显改变人物身份，不要过度磨皮，不要生成夸张网红脸。
9. 如果审美偏好里有 operation_preferences，说明这是历史反馈中她更喜欢的参数倾向，请优先贴近这些值。

照片分析：
{analysis}

审美偏好：
{preference}

用户备注：
{user_note}
"""


DEFAULT_PLANS = {
    "plans": [
        {
            "name": "自然清透版",
            "description": "轻微提亮，改善肤色和通透感，尽量保持真实。",
            "operations": {
                "brightness": 1.08,
                "contrast": 1.04,
                "saturation": 1.03,
                "warmth": 1.02,
                "skin_smoothing": 0.12,
                "sharpen": 0.05,
                "vignette": 0.0,
                "face_slimming": 0.08,
                "chin_refine": 0.06,
                "eye_brighten": 0.10,
                "lip_tint": 0.08,
                "face_softening": 0.10,
            },
        },
        {
            "name": "温柔氛围版",
            "description": "整体更柔和温暖，适合约会和旅行照片。",
            "operations": {
                "brightness": 1.06,
                "contrast": 0.98,
                "saturation": 1.06,
                "warmth": 1.08,
                "skin_smoothing": 0.18,
                "sharpen": 0.02,
                "vignette": 0.08,
                "face_slimming": 0.10,
                "chin_refine": 0.08,
                "eye_brighten": 0.08,
                "lip_tint": 0.15,
                "face_softening": 0.16,
            },
        },
        {
            "name": "朋友圈精修版",
            "description": "更明亮精致，但控制在不过度失真的范围内。",
            "operations": {
                "brightness": 1.12,
                "contrast": 1.08,
                "saturation": 1.05,
                "warmth": 1.03,
                "skin_smoothing": 0.25,
                "sharpen": 0.08,
                "vignette": 0.03,
                "face_slimming": 0.18,
                "chin_refine": 0.14,
                "eye_brighten": 0.16,
                "lip_tint": 0.20,
                "face_softening": 0.20,
            },
        },
    ]
}


def generate_edit_plans(
    analysis: dict,
    preference: dict,
    user_note: str,
    text_model: str,
) -> list[dict]:
    try:
        raw = chat_text(
            text_model,
            PLAN_PROMPT.format(
                analysis=analysis,
                preference=preference,
                user_note=user_note or "无",
            ),
        )
    except Exception:
        return _apply_operation_preferences(DEFAULT_PLANS["plans"], preference)

    parsed = parse_json_object(raw, fallback=DEFAULT_PLANS)
    plans = parsed.get("plans", DEFAULT_PLANS["plans"])
    if not isinstance(plans, list) or not plans:
        plans = DEFAULT_PLANS["plans"]
    return _apply_operation_preferences(plans, preference)


def _apply_operation_preferences(plans: list[dict], preference: dict) -> list[dict]:
    operation_preferences = preference.get("operation_preferences") or {}
    if not operation_preferences:
        return [_with_default_operations(plan) for plan in plans]

    adapted_plans = []
    for plan in plans:
        adapted = dict(plan)
        operations = dict(_with_default_operations(plan)["operations"])
        for key, preferred_value in operation_preferences.items():
            if key not in operations:
                continue
            blend = 0.35
            operations[key] = round(
                operations[key] * (1 - blend) + float(preferred_value) * blend,
                4,
            )
        adapted["operations"] = operations
        adapted["description"] = _append_memory_note(adapted.get("description", ""))
        adapted_plans.append(adapted)
    return adapted_plans


def _with_default_operations(plan: dict) -> dict:
    default_operations = DEFAULT_PLANS["plans"][0]["operations"]
    operations = dict(default_operations)
    operations.update(plan.get("operations", {}))
    normalized = {}
    ranges = {
        "brightness": (0.85, 1.20),
        "contrast": (0.85, 1.20),
        "saturation": (0.85, 1.20),
        "warmth": (0.85, 1.20),
        "skin_smoothing": (0.0, 0.5),
        "sharpen": (0.0, 0.5),
        "vignette": (0.0, 0.5),
        "face_slimming": (0.0, 0.5),
        "chin_refine": (0.0, 0.5),
        "eye_brighten": (0.0, 0.5),
        "lip_tint": (0.0, 0.5),
        "face_softening": (0.0, 0.5),
    }
    for key, value in operations.items():
        if key not in ranges:
            continue
        low, high = ranges[key]
        normalized[key] = max(low, min(high, float(value)))
    adapted = dict(plan)
    adapted["operations"] = normalized
    return adapted


def _append_memory_note(description: str) -> str:
    note = "已结合历史反馈偏好微调参数。"
    if note in description:
        return description
    return f"{description} {note}".strip()
