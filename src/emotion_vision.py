"""CPU facial emotion inference for a TorchScript MobileNetV2 trained on RAF-DB.

Provides image preprocessing (optional Haar cascade face detection) and an
``EmotionVisionClassifier`` that maps webcam frames to an emotion, a smooth
pressure modifier, and a tier for the Nightmare Foxy game logic.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

EMOTIONS = ("surprise", "fear", "disgust", "happy", "sad", "angry", "neutral")
IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EMOTION_MODIFIERS = {
    "fear": 1.60,
    "surprise": 1.45,
    "angry": 1.20,
    "sad": 1.15,
    "disgust": 1.10,
    "neutral": 1.00,
    "happy": 0.80,
}
EMOTION_TIERS = {
    "fear": "critical",
    "surprise": "critical",
    "angry": "warning",
    "sad": "warning",
    "disgust": "warning",
    "neutral": "good",
    "happy": "good",
}

_CASCADE = None
_CASCADE_TRIED = False


def _get_cascade():
    """Lazy-load the Haar cascade once; return None if unavailable."""
    global _CASCADE, _CASCADE_TRIED
    if cv2 is None or not hasattr(cv2, "CascadeClassifier"):
        return None
    if not _CASCADE_TRIED:
        _CASCADE_TRIED = True
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(path)
        _CASCADE = None if cascade.empty() else cascade
    return _CASCADE


def _open_image(source) -> Image.Image:
    """Open any supported source as an RGB PIL image."""
    try:
        if isinstance(source, Image.Image):
            img = source.convert("RGB")
        elif isinstance(source, (bytes, bytearray)):
            if not source:
                raise ValueError("empty")
            img = Image.open(io.BytesIO(bytes(source))).convert("RGB")
        elif isinstance(source, (str, Path)):
            img = Image.open(source).convert("RGB")
        else:
            raise ValueError("unsupported")
    except Exception as exc:
        raise ValueError("invalid or empty image payload") from exc
    if img.width < 16 or img.height < 16:
        raise ValueError("invalid or empty image payload")
    return img


def _center_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def preprocess_image(
    source, require_face: bool = False
) -> tuple[np.ndarray | None, bool, list[int] | None]:
    """Detect/crop the face and return a (1, 3, 224, 224) float32 tensor."""
    img = _open_image(source)
    cascade = _get_cascade()
    face_box: list[int] | None = None

    if cascade is not None:
        gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=4, minSize=(36, 36)
        )
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
            mx, my = int(round(w * 0.18)), int(round(h * 0.18))
            left = max(0, int(x) - mx)
            top = max(0, int(y) - my)
            right = min(img.width, int(x) + int(w) + mx)
            bottom = min(img.height, int(y) + int(h) + my)
            crop = img.crop((left, top, right, bottom))
            face_detected = True
            face_box = [int(x), int(y), int(w), int(h)]
        else:
            if require_face:
                return None, False, None
            crop = _center_square(img)
            face_detected = False
    else:
        crop = _center_square(img)
        face_detected = True

    try:
        resample = Image.Resampling.BILINEAR
    except AttributeError:
        resample = Image.BILINEAR
    crop = crop.resize((IMG_SIZE, IMG_SIZE), resample)

    arr = np.asarray(crop, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    tensor = np.ascontiguousarray(arr, dtype=np.float32)
    return tensor, face_detected, face_box


def _emotion_reason(emotion: str, conf: float, mod: float) -> str:
    """Short operator message describing the Nightmare Foxy reflex."""
    if emotion in ("fear", "surprise"):
        return (
            f"{emotion.title()} detected ({conf:.0%}): "
            f"Nightmare Foxy senses panic ({mod:.2f}x sprint pressure)."
        )
    if emotion == "happy":
        return f"Calm expression ({conf:.0%}): steady nerves dampen Foxy pressure ({mod:.2f}x)."
    if emotion == "neutral":
        return f"Neutral gaze ({conf:.0%}): baseline Foxy patrol pressure ({mod:.2f}x)."
    return (
        f"{emotion.title()} detected ({conf:.0%}): "
        f"elevated tension nudges Foxy ({mod:.2f}x)."
    )


def _load_json(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


class EmotionVisionClassifier:
    """TorchScript MobileNetV2 emotion classifier running on CPU."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.schema = _load_json(self.model_dir / "schema.json")
        self.metadata = _load_json(self.model_dir / "metadata.json")
        self.emotions = tuple(self.schema.get("emotions", EMOTIONS))
        self.temperature = float(self.schema.get("temperature", 1.0))
        self.model_name = str(self.schema.get("model_name", "MobileNetV2_RAFDB"))
        self.model = torch.jit.load(
            str(self.model_dir / "emotion_cnn.pt"), map_location="cpu"
        )
        self.model.eval()

    def predict(self, source, require_face: bool = False) -> dict:
        t0 = time.perf_counter()
        tensor, face_detected, face_box = preprocess_image(
            source, require_face=require_face
        )

        if tensor is None:
            return {
                "emotion": "no_face",
                "probabilities": {e: 0.0 for e in self.emotions},
                "confidence": 0.0,
                "face_detected": False,
                "face_box": None,
                "emotion_modifier": 1.0,
                "tier": "good",
                "reason": "No face detected in webcam frame; holding baseline Foxy pace.",
                "model_used": self.model_name,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        with torch.no_grad():
            logits = self.model(torch.from_numpy(tensor))
            probs = (
                torch.softmax(logits / max(self.temperature, 0.05), dim=1)[0]
                .cpu()
                .numpy()
            )

        top_idx = int(np.argmax(probs))
        top_emotion = self.emotions[top_idx]
        conf = float(probs[top_idx])

        mod = float(
            sum(
                float(p) * EMOTION_MODIFIERS.get(e, 1.0)
                for e, p in zip(self.emotions, probs)
            )
        )
        mod = round(min(max(mod, 0.5), 1.8), 3)

        return {
            "emotion": top_emotion,
            "probabilities": {
                e: round(float(p), 4) for e, p in zip(self.emotions, probs)
            },
            "confidence": round(conf, 4),
            "face_detected": bool(face_detected),
            "face_box": face_box,
            "emotion_modifier": mod,
            "tier": EMOTION_TIERS.get(top_emotion, "good"),
            "reason": _emotion_reason(top_emotion, conf, mod),
            "model_used": self.model_name,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
