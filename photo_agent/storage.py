from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from photo_agent.models import Feedback, Photo, PreferenceProfile, UploadedFileLike, now_iso


class Storage:
    def __init__(self, base_dir: str | Path = "data") -> None:
        self.base_dir = Path(base_dir)
        self.uploads_dir = self.base_dir / "uploads"
        self.outputs_dir = self.base_dir / "outputs"
        self.profiles_dir = self.base_dir / "profiles"
        self.feedback_dir = self.base_dir / "feedback"
        for directory in [
            self.uploads_dir,
            self.outputs_dir,
            self.profiles_dir,
            self.feedback_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    def save_upload(self, uploaded_file: UploadedFileLike, user_note: str = "") -> Photo:
        suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
        photo = Photo(original_path="", user_note=user_note)
        output_path = self.uploads_dir / f"{photo.id}{suffix}"
        output_path.write_bytes(uploaded_file.getbuffer())
        photo.original_path = str(output_path)
        self._write_json(self.uploads_dir / f"{photo.id}.json", photo.model_dump())
        return photo

    def output_path(self, photo_id: str, version_name: str) -> Path:
        invalid_chars = '<>:"/\\|?*'
        safe_name = "".join(
            char if char not in invalid_chars and ord(char) >= 32 else "_"
            for char in version_name
        ).strip(" ._")
        if not safe_name:
            safe_name = "version"
        return self.outputs_dir / f"{photo_id}_{safe_name}.jpg"

    def data_stats(self) -> dict[str, Any]:
        upload_files = [path for path in self.uploads_dir.glob("*") if path.is_file()]
        output_files = [path for path in self.outputs_dir.glob("*") if path.is_file()]
        feedback_files = [path for path in self.feedback_dir.glob("*") if path.is_file()]
        profile_files = [path for path in self.profiles_dir.glob("*") if path.is_file()]
        all_files = upload_files + output_files + feedback_files + profile_files
        return {
            "uploads": len(upload_files),
            "outputs": len(output_files),
            "feedback_files": len(feedback_files),
            "profile_files": len(profile_files),
            "total_size_mb": round(sum(path.stat().st_size for path in all_files) / 1024 / 1024, 2),
        }

    def cleanup_keep_recent_photos(self, keep_recent: int = 30) -> dict[str, int]:
        photo_ids = self._photo_ids_by_recent_upload()
        stale_photo_ids = set(photo_ids[keep_recent:])
        deleted_files = 0
        for photo_id in stale_photo_ids:
            deleted_files += self.delete_photo_assets(photo_id)
        return {"deleted_photos": len(stale_photo_ids), "deleted_files": deleted_files}

    def clear_image_cache(self) -> dict[str, int]:
        deleted_files = 0
        for directory in [self.uploads_dir, self.outputs_dir]:
            for path in directory.glob("*"):
                if path.is_file():
                    path.unlink()
                    deleted_files += 1
        return {"deleted_files": deleted_files}

    def reset_preference_memory(self, profile_id: str = "girlfriend_default") -> PreferenceProfile:
        profile = PreferenceProfile(profile_id=profile_id)
        self.save_preference(profile)
        return profile

    def delete_feedback_memory(self, profile_id: str = "girlfriend_default") -> dict[str, int]:
        deleted_files = 0
        for path in self.feedback_dir.glob("*"):
            if path.is_file() and self._is_inside_data_dir(path):
                path.unlink()
                deleted_files += 1
        self.reset_preference_memory(profile_id=profile_id)
        return {"deleted_feedback_files": deleted_files}

    def delete_photo_assets(self, photo_id: str) -> int:
        deleted_files = 0
        candidates = list(self.uploads_dir.glob(f"{photo_id}.*"))
        candidates.extend(self.outputs_dir.glob(f"{photo_id}_*"))
        for path in candidates:
            if path.is_file() and self._is_inside_data_dir(path):
                path.unlink()
                deleted_files += 1
        return deleted_files

    def load_preference(self, profile_id: str = "girlfriend_default") -> PreferenceProfile:
        path = self.profiles_dir / f"{profile_id}.json"
        if not path.exists():
            profile = PreferenceProfile(profile_id=profile_id)
            self.save_preference(profile)
            return profile
        profile = PreferenceProfile.model_validate_json(path.read_text(encoding="utf-8"))
        if profile.feedback_summary and not profile.operation_preferences:
            self._migrate_text_feedback_to_operations(profile)
            self.save_preference(profile)
        return profile

    def save_preference(self, profile: PreferenceProfile) -> None:
        profile.updated_at = now_iso()
        self._write_json(self.profiles_dir / f"{profile.profile_id}.json", profile.model_dump())

    def save_feedback(
        self,
        photo_id: str,
        selected_version: str,
        feedback_text: str,
        selected_operations: dict[str, float] | None = None,
        profile_id: str = "girlfriend_default",
    ) -> Feedback:
        selected_operations = selected_operations or {}
        preference_update = self._feedback_to_operation_update(
            feedback_text,
            selected_operations,
        )
        feedback = Feedback(
            photo_id=photo_id,
            selected_version=selected_version,
            feedback_text=feedback_text,
            selected_operations=selected_operations,
            preference_update=preference_update,
        )
        path = self.feedback_dir / "feedback_history.json"
        history = self._read_json(path, default=[])
        history.append(feedback.model_dump())
        self._write_json(path, history)
        self._update_profile_from_feedback(feedback, profile_id=profile_id)
        return feedback

    def _update_profile_from_feedback(self, feedback: Feedback, profile_id: str) -> None:
        profile = self.load_preference(profile_id)
        line = f"- Selected {feedback.selected_version}: {feedback.feedback_text}".strip()
        profile.feedback_count += 1
        profile.operation_preferences = self._merge_operation_preferences(
            profile.operation_preferences,
            feedback.preference_update,
            profile.feedback_count,
        )
        profile.feedback_summary = "\n".join(
            item for item in [profile.feedback_summary, line] if item
        )[-2000:]
        self._apply_text_feedback_rules(profile, feedback.feedback_text)
        self.save_preference(profile)

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_json(self, path: Path, data: Any) -> None:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _feedback_to_operation_update(
        self,
        feedback_text: str,
        selected_operations: dict[str, float],
    ) -> dict[str, float]:
        update = dict(selected_operations)
        text = feedback_text.lower()
        adjustments = {
            "brightness": [
                (["再亮", "亮一点", "更亮", "不够亮", "白一点"], 0.04),
                (["太亮", "过曝", "太白"], -0.04),
            ],
            "contrast": [
                (["更通透", "清晰一点", "质感"], 0.03),
                (["太硬", "太锐", "不自然"], -0.03),
            ],
            "saturation": [
                (["颜色淡", "没气色", "鲜艳一点"], 0.03),
                (["太艳", "太浓"], -0.04),
            ],
            "warmth": [
                (["暖一点", "温柔", "气色"], 0.03),
                (["太黄", "冷一点"], -0.04),
            ],
            "skin_smoothing": [
                (["皮肤干净", "磨皮", "痘印"], 0.04),
                (["太假", "塑料", "没纹理", "过度磨皮"], -0.06),
            ],
            "sharpen": [
                (["清晰", "锐一点"], 0.03),
                (["太锐", "锐化"], -0.04),
            ],
            "face_slimming": [
                (["脸小", "瘦脸", "脸再小"], 0.04),
                (["不要瘦脸", "脸不要", "不像本人"], -0.06),
            ],
            "chin_refine": [
                (["双下巴", "下巴", "下颌"], 0.04),
                (["下巴太尖", "不像本人"], -0.05),
            ],
            "eye_brighten": [
                (["眼睛亮", "有神"], 0.04),
                (["眼睛太亮", "假"], -0.04),
            ],
            "lip_tint": [
                (["口红", "唇色", "气色", "没血色"], 0.04),
                (["口红太重", "唇色太浓", "太红"], -0.06),
            ],
            "face_softening": [
                (["柔和", "皮肤干净", "脸僵"], 0.03),
                (["太糊", "太假", "没纹理"], -0.05),
            ],
        }
        for key, rules in adjustments.items():
            value = float(update.get(key, 0.0))
            for keywords, delta in rules:
                if any(keyword in text for keyword in keywords):
                    value += delta
            update[key] = value
        return update

    def _migrate_text_feedback_to_operations(self, profile: PreferenceProfile) -> None:
        baseline = {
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
        }
        migrated = self._feedback_to_operation_update(profile.feedback_summary, baseline)
        profile.feedback_count = max(profile.feedback_count, 1)
        profile.operation_preferences = self._merge_operation_preferences(
            {},
            migrated,
            profile.feedback_count,
        )
        self._apply_text_feedback_rules(profile, profile.feedback_summary)

    def _merge_operation_preferences(
        self,
        current: dict[str, float],
        update: dict[str, float],
        feedback_count: int,
    ) -> dict[str, float]:
        merged = dict(current)
        weight = min(0.45, 1 / max(feedback_count, 2))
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
        for key, value in update.items():
            if key not in ranges:
                continue
            old_value = float(merged.get(key, value))
            new_value = old_value * (1 - weight) + float(value) * weight
            low, high = ranges[key]
            merged[key] = round(max(low, min(high, new_value)), 4)
        return merged

    def _apply_text_feedback_rules(self, profile: PreferenceProfile, feedback_text: str) -> None:
        text = feedback_text.lower()
        if any(keyword in text for keyword in ["太假", "不像本人", "网红"]):
            profile.retouch_strength = "轻度自然"
            if "不要过度修饰" not in profile.taboo_rules:
                profile.taboo_rules.append("不要过度修饰")
        if any(keyword in text for keyword in ["自然", "清透", "真实"]):
            profile.overall_style = "自然清透"
        if any(keyword in text for keyword in ["口红", "唇色", "气色"]):
            profile.skin_preference = "自然提亮并增强气色"

    def _photo_ids_by_recent_upload(self) -> list[str]:
        metadata_files = sorted(
            self.uploads_dir.glob("*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return [path.stem for path in metadata_files]

    def _is_inside_data_dir(self, path: Path) -> bool:
        return self.base_dir.resolve() in path.resolve().parents
