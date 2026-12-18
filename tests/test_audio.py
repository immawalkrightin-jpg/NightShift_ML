import base64
import csv
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from app import app  # noqa: E402
from audio_features import (N_SAMPLES, SELECTED_CATEGORIES, SR, TABULAR_FEATURES,  # noqa: E402
                            extract_log_mel, extract_tabular_features, load_audio,
                            mel_preview_uint8)

AUDIO_MODELS = ROOT / "models" / "audio"
ESC_META = ROOT / "data" / "esc50" / "ESC-50-master" / "meta" / "esc50.csv"
DOOR_URL, INJECT_URL = "/sim/security/door", "/sim/security/inject"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pool():
    return _json(AUDIO_MODELS / "audio_replay_pool.json")


def _clip_id(clip):
    return clip.get("clip_id") or clip.get("id")


def _silence_wav_bytes(seconds=1.0, sr=22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.zeros(int(seconds * sr), dtype=np.int16).tobytes())
    return buf.getvalue()


@pytest.fixture
def sim_client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("INFERENCE_LOG", str(tmp_path / "inference_log.csv"))
    with TestClient(app) as client:
        assert client.post("/sim/reset").status_code == 200
        yield client, tmp_path


def test_esc50_zero_leakage_and_fold5_pool():
    pool = _pool()
    assert pool["fold"] == 5 and len(pool["clips"]) == 24
    for clip in pool["clips"]:
        assert (AUDIO_MODELS / clip["wav_file"]).exists()
        assert not {"predicted_group", "threat_probability"} & clip.keys()
    if ESC_META.exists():
        with ESC_META.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["category"] in SELECTED_CATEGORIES]
        train = {r["src_file"] for r in rows if int(r["fold"]) < 5}
        test = {r["src_file"] for r in rows if int(r["fold"]) == 5}
        assert train.isdisjoint(test)
        fold5_names = {r["filename"] for r in rows if int(r["fold"]) == 5}
        assert all(c["esc_filename"] in fold5_names for c in pool["clips"])


def test_audio_features_and_silence_safety():
    first, _ = load_audio(AUDIO_MODELS / _pool()["clips"][0]["wav_file"])
    for y in (first, np.zeros(N_SAMPLES, dtype=np.float32)):
        feats = extract_tabular_features(y)
        assert set(feats) == set(TABULAR_FEATURES)
        assert all(isinstance(v, float) and np.isfinite(v) for v in feats.values())
        mel = extract_log_mel(y)
        assert mel.shape == (1, 64, 128) and mel.dtype == np.float32
        assert np.isfinite(mel).all()
        preview = np.asarray(mel_preview_uint8(mel))
        assert preview.shape == (32, 48) and np.issubdtype(preview.dtype, np.integer)
        assert preview.min() >= 0 and preview.max() <= 255
    assert SR > 0


def test_audio_metadata_quality():
    meta, schema = _json(AUDIO_MODELS / "metadata.json"), _json(AUDIO_MODELS / "schema.json")
    assert schema
    assert meta["vram_mb"] == 0
    assert meta["winner"] in ("mel_cnn", "mfcc")
    assert meta["fold5"]["mel_cnn"]["threat_pr_auc"] > 0.85
    assert meta["fold5"]["classical"]["threat_pr_auc"] > 0.85
    assert meta["cue"]["cue_accuracy"] > 0.40
    assert meta["p95_latency_ms"] < 500


def test_audio_schema_clip_and_predict_routes(sim_client):
    client, _ = sim_client
    schema = client.get("/audio/schema")
    assert schema.status_code == 200
    assert {"tabular_features", "groups", "thresholds", "winner", "stats"} <= schema.json().keys()
    clip = _pool()["clips"][0]
    served = client.get(f"/sim/audio/clip/{_clip_id(clip)}")
    assert served.status_code == 200 and served.headers["content-type"].startswith("audio/wav")
    assert client.get("/sim/audio/clip/does_not_exist").status_code == 404
    raw = (AUDIO_MODELS / clip["wav_file"]).read_bytes()
    headers = {"content-type": "audio/wav"}
    keys = {"predicted_group", "probabilities", "threat_probability", "tier", "top_cue",
            "preview_mel", "reasons", "latency_ms"}
    for model in ("mel_cnn", "mfcc"):
        res = client.post(f"/predict/audio?model={model}", content=raw, headers=headers)
        assert res.status_code == 200
        body = res.json()
        assert keys <= body.keys()
        assert len(body["preview_mel"]) == 32 and len(body["preview_mel"][0]) == 48
    encoded = {"audio_b64": base64.b64encode(raw).decode()}
    assert client.post("/predict/audio", json=encoded).status_code == 200
    bad = client.post("/predict/audio", content=b"not_a_wav" * 10, headers=headers)
    assert bad.status_code == 400
    bogus = client.post("/predict/audio?model=bogus", content=raw, headers=headers)
    assert bogus.status_code == 422


def test_security_scan_and_mic_lure(sim_client):
    client, _ = sim_client
    sec = client.get("/sim/state").json()["security"]
    assert sec["power_pct"] == 100.0
    assert len(sec["cameras"]) == 13 and len(sec["units"]) == 6
    assert all(f"CAM_0{i}" in sec["cameras"] for i in range(1, 9))
    assert all(f"VENT_0{i}" in sec["cameras"] for i in range(1, 6))
    assert sec["night"] == 1
    assert sec["units"]["UNIT-01"]["location"] == "CAM_03"
    assert sec["units"]["UNIT-02"]["location"] == "CAM_03"
    assert sec["units"]["UNIT-03"]["location"] == "CAM_07" and sec["units"]["UNIT-03"]["phase"] == "inactive"
    assert sec["units"]["UNIT-04"]["location"] == "CAM_06" and sec["units"]["UNIT-04"]["role"] == "vent_only"
    res = client.post("/sim/security/scan", json={"cam_id": "CAM_03"})
    assert res.status_code == 200
    scan = res.json()["scan"]
    assert scan["unit_detected"] is True
    assert scan["clip_url"].startswith("/sim/audio/clip/") and len(scan["preview_mel"]) == 32
    headers = {"content-type": "audio/wav"}
    res = client.post("/sim/security/mic", content=_silence_wav_bytes(), headers=headers)
    assert res.status_code == 200
    mic = res.json()["mic"]
    assert mic["is_silent"] is True and mic["threat_probability"] == 0.0
    clip = next(c for c in _pool()["clips"] if "office_noise" in c.values())
    raw = (AUDIO_MODELS / clip["wav_file"]).read_bytes()
    res = client.post("/sim/security/mic", content=raw, headers=headers)
    assert res.status_code == 200
    body = res.json()
    assert body["mic"]["is_silent"] is False and body["mic"]["threat_probability"] > 0.35
    assert body["state"]["security"]["mic_alerts"] >= 1


def test_security_doors_power_breach_and_logs(sim_client):
    client, log_dir = sim_client

    def post(url, payload=None):
        return client.post(url, json=payload)

    def state():
        return client.get("/sim/state").json()

    def unit_at_door():
        units = state()["security"]["units"]
        if isinstance(units, dict):
            return units["UNIT-02"]["at_door"]
        return next(u for u in units if "UNIT-02" in u.values())["at_door"]

    def inject_twice():
        for _ in range(2):
            assert post(INJECT_URL, {"unit_id": "UNIT-02"}).status_code == 200

    for url, payload in ((DOOR_URL, {"side": "bogus", "closed": True}),
                         ("/sim/security/view", {"view": "bogus"}),
                         ("/sim/security/camera", {"cam_id": "CAM_99"}),
                         (INJECT_URL, {"unit_id": "UNIT-99"})):
        assert post(url, payload).status_code == 422
    assert post("/sim/security/view", {"view": "cctv"}).status_code == 200
    assert post("/sim/security/camera", {"cam_id": "VENT_01"}).status_code == 200
    assert post("/sim/security/camera", {"cam_id": "CAM_06"}).status_code == 200
    n1 = post("/sim/security/night", {"night": 1})
    assert n1.status_code == 200 and n1.json()["security"]["night"] == 1
    assert n1.json()["security"]["units"]["UNIT-03"]["phase"] == "inactive"
    assert n1.json()["security"]["units"]["UNIT-04"]["phase"] == "inactive"
    assert n1.json()["security"]["units"]["UNIT-05"]["phase"] == "inactive"
    assert n1.json()["security"]["units"]["UNIT-06"]["phase"] == "inactive"
    n2 = post("/sim/security/night", {"night": 2})
    assert n2.status_code == 200 and n2.json()["security"]["units"]["UNIT-05"]["phase"] == "observing"
    assert n2.json()["security"]["units"]["UNIT-04"]["phase"] == "inactive"
    n3 = post("/sim/security/night", {"night": 3})
    assert n3.status_code == 200 and n3.json()["security"]["units"]["UNIT-03"]["phase"] == "deactivated"
    assert n3.json()["security"]["units"]["UNIT-04"]["phase"] == "observing"
    assert post("/sim/security/night", {"night": 4}).status_code == 200
    assert state()["security"]["units"]["UNIT-06"]["phase"] == "observing"
    assert state()["security"]["units"]["UNIT-06"]["location"] == "CAM_05"
    sn = post("/sim/security/snare", {"cam_id": "VENT_02"})
    assert sn.status_code == 200 and sn.json()["security"]["vent_snare"] == "VENT_02"
    assert post("/sim/security/snare", {"cam_id": None}).status_code == 200
    pl = post("/sim/security/pulse", {"cam_id": "CAM_03"})
    assert pl.status_code == 200 and pl.json()["pulse"]["cooldown"] == 3
    assert post("/sim/security/pulse", {"cam_id": "CAM_03"}).status_code == 400
    assert post(DOOR_URL, {"side": "vent", "closed": True}).status_code == 200
    assert state()["security"]["vent_door_closed"] is True
    assert post(DOOR_URL, {"side": "vent", "closed": False}).status_code == 200

    # Test Nightmare Foxy door slam drain + retreat
    for _ in range(2):
        assert post(INJECT_URL, {"unit_id": "UNIT-06"}).status_code == 200
    assert post(DOOR_URL, {"side": "left", "closed": True}).status_code == 200
    assert post("/sim/step").status_code == 200
    sec_fx = state()["security"]
    assert sec_fx["foxy_slams"] == 1 and sec_fx["door_blocks"] == 1
    assert sec_fx["foxy_slam_side"] == "left"
    assert sec_fx["units"]["UNIT-06"]["location"] == "CAM_05"
    assert sec_fx["units"]["UNIT-06"]["learned"] is True

    inject_twice()
    assert unit_at_door() is True
    assert post("/sim/step").status_code == 200
    sec = state()["security"]
    assert sec["door_blocks"] == 2 and sec["power_pct"] < 97.0
    assert unit_at_door() is False

    assert post(DOOR_URL, {"side": "left", "closed": False}).status_code == 200
    inject_twice()
    for _ in range(2):
        post("/sim/step")
    final = state()
    assert final["status"] == "failed" and final["cause"] == "security_breach"

    for name in ("security_incidents.csv", "player_sessions.csv"):
        with (log_dir / name).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames and len(list(reader)) >= 1
    lines = (log_dir / "shift_summaries.jsonl").read_text(encoding="utf-8").splitlines()
    summaries = [json.loads(line) for line in lines if line.strip()]
    assert any(s.get("cause") == "security_breach" and s.get("door_blocks") == 2 for s in summaries)
