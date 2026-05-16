from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from photo_agent.models import EditVersion
from photo_agent.storage import Storage


def edit_images(photo_id: str, image_path: str, edit_plans: list[dict]) -> list[dict]:
    storage = Storage()
    versions: list[dict] = []
    source = Image.open(image_path).convert("RGB")
    for plan in edit_plans:
        name = plan.get("name", "edited")
        operations = _normalize_operations(plan.get("operations", {}))
        edited = apply_operations(source, operations)
        output_path = storage.output_path(photo_id, name)
        edited.save(output_path, quality=88, optimize=True)
        version = EditVersion(
            photo_id=photo_id,
            name=name,
            description=plan.get("description", ""),
            output_path=str(output_path),
            operations=operations,
        )
        versions.append(version.model_dump())
    return versions


def apply_operations(image: Image.Image, operations: dict[str, float]) -> Image.Image:
    result = ImageEnhance.Brightness(image).enhance(operations["brightness"])
    result = ImageEnhance.Contrast(result).enhance(operations["contrast"])
    result = ImageEnhance.Color(result).enhance(operations["saturation"])
    result = _adjust_warmth(result, operations["warmth"])

    result = _apply_face_operations(result, operations)

    if operations["skin_smoothing"] > 0:
        result = _soften(result, operations["skin_smoothing"])
    if operations["sharpen"] > 0:
        result = ImageEnhance.Sharpness(result).enhance(1 + operations["sharpen"])
    if operations["vignette"] > 0:
        result = _apply_vignette(result, operations["vignette"])
    return result


def _normalize_operations(raw: dict) -> dict[str, float]:
    defaults = {
        "brightness": 1.0,
        "contrast": 1.0,
        "saturation": 1.0,
        "warmth": 1.0,
        "skin_smoothing": 0.0,
        "sharpen": 0.0,
        "vignette": 0.0,
        "face_slimming": 0.0,
        "chin_refine": 0.0,
        "eye_brighten": 0.0,
        "lip_tint": 0.0,
        "face_softening": 0.0,
    }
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
    normalized = {}
    for key, default in defaults.items():
        value = float(raw.get(key, default))
        low, high = ranges[key]
        normalized[key] = max(low, min(high, value))
    return normalized


def _adjust_warmth(image: Image.Image, warmth: float) -> Image.Image:
    array = np.array(image).astype(np.float32)
    array[:, :, 0] *= warmth
    array[:, :, 2] *= 2 - warmth
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def _soften(image: Image.Image, amount: float) -> Image.Image:
    radius = max(0.1, amount * 4)
    blurred = image.filter(ImageFilter.GaussianBlur(radius=radius))
    return Image.blend(image, blurred, alpha=min(amount, 0.35))


def _apply_face_operations(image: Image.Image, operations: dict[str, float]) -> Image.Image:
    face_slimming = operations["face_slimming"]
    chin_refine = operations["chin_refine"]
    eye_brighten = operations["eye_brighten"]
    lip_tint = operations["lip_tint"]
    face_softening = operations["face_softening"]
    if max(face_slimming, chin_refine, eye_brighten, lip_tint, face_softening) <= 0:
        return image

    array = np.array(image)
    faces = _detect_faces(array)
    if not faces:
        return image

    edited = array.copy()
    for face in faces[:3]:
        if face_slimming > 0 or chin_refine > 0:
            edited = _slim_face(edited, face, face_slimming, chin_refine)
        if face_softening > 0:
            edited = _soften_face(edited, face, face_softening)
        if eye_brighten > 0:
            edited = _brighten_eyes(edited, face, eye_brighten)
        if lip_tint > 0:
            edited = _tint_lips(edited, face, lip_tint)
    return Image.fromarray(edited)


def _detect_faces(array: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return sorted([tuple(map(int, face)) for face in faces], key=lambda item: item[2] * item[3], reverse=True)


def _slim_face(
    array: np.ndarray,
    face: tuple[int, int, int, int],
    face_slimming: float,
    chin_refine: float,
) -> np.ndarray:
    x, y, w, h = face
    pad_x = int(w * 0.08)
    pad_y = int(h * 0.04)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(array.shape[1], x + w + pad_x)
    y1 = min(array.shape[0], y + h + pad_y)
    roi = array[y0:y1, x0:x1]
    if roi.size == 0:
        return array

    height, width = roi.shape[:2]
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    cx = width / 2
    cy = height * 0.54
    dx = (xs - cx) / max(cx, 1)
    dy = (ys - cy) / max(height, 1)
    lower_weight = np.clip((ys - height * 0.32) / (height * 0.68), 0, 1)
    side_weight = np.clip(np.abs(dx), 0, 1) ** 0.7
    oval_weight = np.exp(-((dx / 0.95) ** 2 + (dy / 0.78) ** 2))
    slim_strength = face_slimming * 0.28 * lower_weight * side_weight * oval_weight
    chin_strength = chin_refine * 0.22 * np.clip((ys - height * 0.58) / (height * 0.42), 0, 1) * oval_weight

    map_x = xs + (xs - cx) * (slim_strength + chin_strength)
    map_y = ys + (ys - height * 0.70) * chin_strength * 0.25
    remapped = cv2.remap(
        roi,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    mask = np.clip((slim_strength + chin_strength) * 6, 0, 1)
    blended = (roi * (1 - mask[:, :, None]) + remapped * mask[:, :, None]).astype(np.uint8)
    result = array.copy()
    result[y0:y1, x0:x1] = blended
    return result


def _soften_face(array: np.ndarray, face: tuple[int, int, int, int], amount: float) -> np.ndarray:
    x, y, w, h = face
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(array.shape[1], x + w), min(array.shape[0], y + h)
    roi = array[y0:y1, x0:x1]
    if roi.size == 0:
        return array
    blurred = cv2.bilateralFilter(roi, d=9, sigmaColor=45 + amount * 60, sigmaSpace=45)
    mask = _ellipse_mask(roi.shape[1], roi.shape[0], center_y=0.52, scale_x=0.92, scale_y=0.96)
    alpha = np.clip(mask * amount * 0.65, 0, 0.32)
    result = array.copy()
    result[y0:y1, x0:x1] = (roi * (1 - alpha[:, :, None]) + blurred * alpha[:, :, None]).astype(np.uint8)
    return result


def _brighten_eyes(array: np.ndarray, face: tuple[int, int, int, int], amount: float) -> np.ndarray:
    x, y, w, h = face
    result = array.copy()
    eye_boxes = [
        (x + int(w * 0.18), y + int(h * 0.28), int(w * 0.26), int(h * 0.16)),
        (x + int(w * 0.56), y + int(h * 0.28), int(w * 0.26), int(h * 0.16)),
    ]
    for ex, ey, ew, eh in eye_boxes:
        result = _blend_brightness(result, ex, ey, ew, eh, amount=amount * 0.45)
    return result


def _tint_lips(array: np.ndarray, face: tuple[int, int, int, int], amount: float) -> np.ndarray:
    x, y, w, h = face
    lx = x + int(w * 0.30)
    ly = y + int(h * 0.66)
    lw = int(w * 0.40)
    lh = int(h * 0.16)
    x0, y0 = max(0, lx), max(0, ly)
    x1, y1 = min(array.shape[1], lx + lw), min(array.shape[0], ly + lh)
    roi = array[y0:y1, x0:x1]
    if roi.size == 0:
        return array

    tint = np.zeros_like(roi)
    tint[:, :, 0] = 185
    tint[:, :, 1] = 55
    tint[:, :, 2] = 82
    mask = _ellipse_mask(roi.shape[1], roi.shape[0], center_y=0.52, scale_x=0.96, scale_y=0.72)
    alpha = np.clip(mask * amount * 0.55, 0, 0.28)
    result = array.copy()
    result[y0:y1, x0:x1] = (roi * (1 - alpha[:, :, None]) + tint * alpha[:, :, None]).astype(np.uint8)
    return result


def _blend_brightness(
    array: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    amount: float,
) -> np.ndarray:
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(array.shape[1], x + width), min(array.shape[0], y + height)
    roi = array[y0:y1, x0:x1]
    if roi.size == 0:
        return array
    brighter = np.clip(roi.astype(np.float32) * (1 + amount) + 8 * amount, 0, 255)
    mask = _ellipse_mask(roi.shape[1], roi.shape[0], center_y=0.5, scale_x=0.86, scale_y=0.68)
    alpha = np.clip(mask * amount, 0, 0.28)
    result = array.copy()
    result[y0:y1, x0:x1] = (roi * (1 - alpha[:, :, None]) + brighter * alpha[:, :, None]).astype(np.uint8)
    return result


def _ellipse_mask(
    width: int,
    height: int,
    center_y: float,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(width), np.arange(height))
    cx = width / 2
    cy = height * center_y
    rx = max(width * scale_x / 2, 1)
    ry = max(height * scale_y / 2, 1)
    distance = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
    return np.clip(1 - distance, 0, 1).astype(np.float32)


def _apply_vignette(image: Image.Image, amount: float) -> Image.Image:
    array = np.array(image).astype(np.float32)
    rows, cols = array.shape[:2]
    kernel_x = cv2.getGaussianKernel(cols, cols * amount)
    kernel_y = cv2.getGaussianKernel(rows, rows * amount)
    kernel = kernel_y @ kernel_x.T
    mask = kernel / kernel.max()
    mask = 1 - (1 - mask) * min(amount, 0.5)
    array *= mask[:, :, np.newaxis]
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
