import copy
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from app import app
from features import build_features

REQUEST_KEYS = ("model", "age", "days_since_replacement", "errors_last_24h", "readings")
TIERS = ("healthy", "early_warning", "critical")
MODELS = ("model1", "model2", "model3", "model4")
STATIC = ("/", "/lab", "/styles.css", "/app.js", "/shift.css", "/shift.js", "/map3d.js", "/audio_fx.js", "/security3d.js", "/security.js", "/machine.glb", "/turbine.glb", "/pizzaria.glb", "/animatronic_1.glb", "/animatronic_2.glb", "/animatronic_3.glb", "/animatronic_4.glb", "/animatronic_5.glb", "/animatronic_6.glb", "/assets/manifest.json", "/assets/voice/jumpscare.wav", "/assets/voice/foxy_bang.wav", "/assets/voice/n4_panic.mp3", "/vendor/three.min.js")


def request_body(preset):
    return copy.deepcopy({k: preset[k] for k in REQUEST_KEYS})


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    path = tmp_path / "inference_log.csv"
    monkeypatch.setenv("INFERENCE_LOG", str(path))
    return path


@pytest.fixture
def client(log_path):
    return TestClient(app)


@pytest.fixture
def presets(client):
    return client.get("/presets").json()


@pytest.fixture
def body(presets):
    return request_body(presets["model1"]["early_warning"])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert "model_version" in data
    assert "component_models" in data


def test_schema(client):
    r = client.get("/schema")
    assert r.status_code == 200
    data = r.json()
    assert "stats" in data
    assert "thresholds" in data
    assert "model_version" in data


def test_presets(client):
    r = client.get("/presets")
    assert r.status_code == 200
    data = r.json()
    for m in MODELS:
        for tier in TIERS:
            assert tier in data[m]


@pytest.mark.parametrize("path", STATIC)
def test_static_routes(client, path):
    assert client.get(path).status_code == 200


def test_predict_valid(client, body, log_path):
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    data = r.json()
    for key in ("failure_probability_24h", "tier", "contributions", "component_scores",
                "thresholds", "model_version", "latency_ms"):
        assert key in data
    assert 0.0 <= data["failure_probability_24h"] <= 1.0
    assert data["contributions"]
    for c in data["contributions"]:
        for key in ("feature", "value", "shap", "direction"):
            assert key in c
    assert isinstance(data["component_scores"], dict)
    log = pd.read_csv(log_path)
    assert len(log) == 1
    row = log.iloc[0]
    assert row["machine_model"] == body["model"]
    assert row["tier"] == data["tier"]
    assert row["probability"] == pytest.approx(data["failure_probability_24h"])


def test_malformed_json(client, log_path):
    r = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert not log_path.exists()


def drop_reading(b):
    b["readings"] = b["readings"][:23]


def break_gap(b):
    t = pd.Timestamp(b["readings"][12]["datetime"]) + pd.Timedelta(minutes=30)
    b["readings"][12]["datetime"] = t.isoformat()


def negative_days(b):
    b["days_since_replacement"]["comp1"] = -1.0


def negative_errors(b):
    b["errors_last_24h"]["error1"] = -1


def too_many_errors(b):
    b["errors_last_24h"]["error1"] = 25


def unknown_model(b):
    b["model"] = "model9"


@pytest.mark.parametrize("mutate", [drop_reading, break_gap, negative_days, negative_errors,
                                    too_many_errors, unknown_model])
def test_invalid_requests(client, body, log_path, mutate):
    mutate(body)
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"
    assert not log_path.exists()


def direct_probability(body, model, features):
    tel = pd.DataFrame(body["readings"])
    tel["datetime"] = pd.to_datetime(tel["datetime"]).astype("datetime64[ns]")
    tel["machineID"] = 1
    last = tel["datetime"].iloc[-1]
    rows = [(last, 1, e) for e, n in body["errors_last_24h"].items() for _ in range(n)] + [(last, 0, "error1")]
    errors = pd.DataFrame(rows, columns=["datetime", "machineID", "errorID"])
    errors["datetime"] = errors["datetime"].astype("datetime64[ns]")
    maint = pd.DataFrame([(last - pd.Timedelta(days=d), 1, c) for c, d in body["days_since_replacement"].items()],
                         columns=["datetime", "machineID", "comp"])
    maint["datetime"] = maint["datetime"].astype("datetime64[ns]")
    machines = pd.DataFrame([{"machineID": 1, "model": body["model"], "age": body["age"]}])
    table = build_features(dict(telemetry=tel, errors=errors, maint=maint, machines=machines))
    return float(model.predict_proba(table[features].tail(1))[0, 1])


@pytest.mark.parametrize("tier", TIERS)
def test_api_matches_direct_model(client, presets, tier):
    body = request_body(presets["model1"][tier])
    model = joblib.load(ROOT / "models" / "model.joblib")
    features = json.loads((ROOT / "models" / "schema.json").read_text())["features"]
    expected = direct_probability(body, model, features)
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert r.json()["failure_probability_24h"] == pytest.approx(expected, abs=1e-6)
