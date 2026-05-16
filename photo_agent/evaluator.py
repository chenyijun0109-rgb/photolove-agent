from __future__ import annotations

from PIL import Image, ImageStat


def evaluate_results(output_versions: list[dict]) -> dict:
    scores: dict[str, float] = {}
    reasons: dict[str, str] = {}
    for version in output_versions:
        score, reason = _score_image(version["output_path"], version.get("operations", {}))
        scores[version["name"]] = score
        reasons[version["name"]] = reason

    best_version = max(scores, key=scores.get) if scores else ""
    return {
        "best_version": best_version,
        "scores": scores,
        "reasons": reasons,
    }


def _score_image(image_path: str, operations: dict) -> tuple[float, str]:
    image = Image.open(image_path).convert("RGB")
    stat = ImageStat.Stat(image)
    brightness = sum(stat.mean) / 3
    brightness_score = 10 - min(abs(brightness - 145) / 18, 4)
    penalty = 0
    if operations.get("skin_smoothing", 0) > 0.3:
        penalty += 0.5
    if operations.get("face_softening", 0) > 0.3:
        penalty += 0.4
    if operations.get("face_slimming", 0) > 0.28:
        penalty += 0.5
    if operations.get("chin_refine", 0) > 0.28:
        penalty += 0.4
    if operations.get("lip_tint", 0) > 0.32:
        penalty += 0.3
    if operations.get("saturation", 1) > 1.12:
        penalty += 0.4
    score = round(max(1, min(10, brightness_score - penalty)), 1)
    reason = "亮度和修图强度较平衡，适合作为候选版本。"
    return score, reason
