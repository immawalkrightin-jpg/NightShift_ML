"""Tests for src/emotion_vision.py and the Night 5 emotion FastAPI routes."""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import app as app_module  # noqa: E402
from emotion_vision import (  # noqa: E402
    EMOTIONS,
    IMG_SIZE,
    EmotionVisionClassifier,
    preprocess_image,
)


def _make_jpeg_bytes(w=128, h=128, color=(120, 90, 80)) -> bytes:
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _write_dummy_emotion_bundle(dest: Path, fear_logit: float = 4.0):
    dest.mkdir(parents=True, exist_ok=True)

    class Dummy(torch.nn.Module):
        def forward(self, x):
            n = x.shape[0]
            logits = torch.tensor([[0.0, fear_logit, 0.0, 0.0, 0.0, 0.0, 0.0]])
            return logits.repeat(n, 1) + 0.0 * x.mean()

    m = Dummy().eval()
    torch.jit.trace(m, torch.zeros(1, 3, 224, 224)).save(str(dest / "emotion_cnn.pt"))
    schema = {
        "model_name": "DummyMobileNetV2",
        "emotions": list(EMOTIONS),
        "temperature": 1.0,
    }
    (dest / "schema.json").write_text(json.dumps(schema))
    (dest / "metadata.json").write_text(json.dumps({"vram_mb": 0}))


def test_preprocess_image_and_error_guards():
    tensor, face_detected, face_box = preprocess_image(_make_jpeg_bytes())
    assert tensor.shape == (1, 3, IMG_SIZE, IMG_SIZE)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()
    assert isinstance(face_detected, (bool, np.bool_))

    for bad in (b"", b"not_an_image" * 10, _make_jpeg_bytes(8, 8)):
        with pytest.raises(ValueError):
            preprocess_image(bad)


def test_emotion_classifier_with_torchscript_bundle(tmp_path):
    _write_dummy_emotion_bundle(tmp_path)
    clf = EmotionVisionClassifier(tmp_path)
    res = clf.predict(_make_jpeg_bytes(), require_face=False)

    assert res["emotion"] == "fear"
    assert res["tier"] == "critical"
    assert res["confidence"] > 0.7
    assert 1.4 <= res["emotion_modifier"] <= 1.65
    assert set(res["probabilities"]) == set(EMOTIONS)
    assert res["latency_ms"] >= 0
    assert "Foxy" in res["reason"]


def test_emotion_routes_with_monkeypatched_bundle(tmp_path, monkeypatch):
    _write_dummy_emotion_bundle(tmp_path / "emotion")
    clf = EmotionVisionClassifier(tmp_path / "emotion")
    monkeypatch.setattr(app_module, "_emotion_clf", clf, raising=False)
    monkeypatch.setattr(app_module, "_emotion", lambda: clf)
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))

    jpeg = _make_jpeg_bytes()
    b64 = base64.b64encode(jpeg).decode()
    client = TestClient(app_module.app)

    assert client.post("/sim/security/night", json={"night": 1}).status_code == 200
    assert client.post("/sim/reset").status_code == 200

    r = client.post(
        "/predict/emotion", content=jpeg, headers={"Content-Type": "image/jpeg"}
    )
    assert r.status_code == 200
    assert r.json()["emotion"] == "fear"
    assert r.json()["confidence"] > 0.7

    r = client.post(
        "/predict/emotion", json={"image_b64": "data:image/jpeg;base64," + b64}
    )
    assert r.status_code == 200
    assert r.json()["emotion"] == "fear"

    bad = client.post(
        "/predict/emotion", content=b"bad" * 30, headers={"Content-Type": "image/jpeg"}
    )
    assert bad.status_code == 400
    assert client.post("/predict/emotion", json={"image_b64": "@@@not base64@@@"}).status_code == 400
    tiny = client.post(
        "/predict/emotion", content=b"123", headers={"Content-Type": "image/jpeg"}
    )
    assert tiny.status_code == 400

    r = client.post("/sim/security/emotion", json={"image_b64": b64, "require_face": False})
    assert r.status_code == 200
    body = r.json()
    assert "emotion" in body and "state" in body
    assert body["emotion"]["smoothed_modifier"] > 1.0
    sec = body["state"]["security"]
    assert sec["emotion_modifier"] == body["emotion"]["smoothed_modifier"]
    assert sec["emotion_label"] == "fear"


def test_emotion_schema_503_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "M", tmp_path)
    client = TestClient(app_module.app)
    assert client.get("/emotion/schema").status_code == 503


def test_trained_rafdb_artifacts_and_live_routes():
    model_dir = ROOT / "models" / "emotion"
    if not (model_dir / "emotion_cnn.pt").exists():
        pytest.skip("RAF-DB emotion_cnn.pt not exported from Colab yet")

    assert (model_dir / "schema.json").exists()
    assert (model_dir / "metadata.json").exists()
    meta = json.loads((model_dir / "metadata.json").read_text())
    assert meta["vram_mb"] == 0
    assert meta["test"]["accuracy"] > 0.72
    assert meta["test"]["macro_f1"] > 0.60

    figs = ROOT / "reports" / "figures"
    for name in (
        "emotion_learning_curves.png",
        "emotion_confusion_matrix.png",
        "emotion_calibration_and_per_class.png",
    ):
        assert (figs / name).exists(), name

    client = TestClient(app_module.app)
    r = client.get("/emotion/schema")
    assert r.status_code == 200
    assert r.json()["model_ready"] is True

    r = client.post(
        "/predict/emotion",
        content=_make_jpeg_bytes(),
        headers={"Content-Type": "image/jpeg"},
    )
    assert r.status_code == 200
    assert r.json()["emotion"] in EMOTIONS
