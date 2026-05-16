from __future__ import annotations

from photo_agent.ollama_client import chat_vision, parse_json_object


ANALYSIS_PROMPT = """
你是一个人像摄影分析 Agent。请分析这张照片，判断女朋友可能不满意的地方。

只输出 JSON，不要输出 Markdown。
字段：
- strengths: 照片优点，字符串数组
- issues: 照片问题，字符串数组
- girlfriend_may_dislike: 她可能不满意的点，字符串数组
- suggested_direction: 推荐修图方向，字符串

注意：保持真实、尊重人物，不要使用冒犯性评价。
用户备注：{user_note}
"""


def analyze_photo(image_path: str, user_note: str, vision_model: str) -> dict:
    fallback = {
        "strengths": ["主体明确"],
        "issues": ["需要改善整体光线和色彩"],
        "girlfriend_may_dislike": ["照片可能不够清透"],
        "suggested_direction": "自然提亮、改善肤色、保持真实感",
    }
    try:
        raw = chat_vision(
            vision_model,
            ANALYSIS_PROMPT.format(user_note=user_note or "无"),
            image_path,
        )
    except Exception as exc:
        fallback["model_error"] = str(exc)
        return fallback
    return parse_json_object(raw, fallback=fallback)
