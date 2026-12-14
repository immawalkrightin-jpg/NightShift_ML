import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402
from cmapss_features import build_cmapss_features, feature_columns, load_fd001, nasa_score  # noqa: E402

DATA = Path(os.environ.get("CMAPSS_DATA", str(ROOT / "data" / "cmapss")))
MODELS = ROOT / "models" / "cmapss"


def test_cmapss_no_future_leakage():
    train, _, _ = load_fd001(DATA)
    sub = train[train["engine_id"].isin(sorted(train["engine_id"].unique())[:3])]
    full = build_cmapss_features(sub)
    trunc = build_cmapss_features(sub[sub["cycle"] <= 60])
    a = full[full["cycle"] == 60].reset_index(drop=True)
    b = trunc[trunc["cycle"] == 60].reset_index(drop=True)
    assert len(a) == 3
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_cmapss_schema_and_nasa_score():
    train, _, _ = load_fd001(DATA)
    feats = feature_columns(build_cmapss_features(train.head(200)))
    schema = json.loads((MODELS / "schema.json").read_text())
    assert len(feats) == 73
    assert feats == schema["features"]
    assert nasa_score([20, 30], [20, 30]) == 0.0
    assert nasa_score([20], [30]) > nasa_score([20], [10])


def test_cmapss_metadata_quality():
    meta = json.loads((MODELS / "metadata.json").read_text())
    assert meta["test_metrics"]["test_rmse"] < 20.0
    assert meta["test_metrics"]["test_r2"] > 0.75


@pytest.fixture
def sim_client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("INFERENCE_LOG", str(tmp_path / "inference_log.csv"))
    client = TestClient(app)
    assert client.post("/sim/reset").status_code == 200
    yield client, tmp_path


def test_night3_asset_and_schema_routes(sim_client):
    client, _ = sim_client
    assert client.get("/turbine.glb").status_code == 200
    assert client.get("/pizzaria.glb").status_code == 200
    r = client.get("/cmapss/schema")
    assert r.status_code == 200
    body = r.json()
    for key in ("features", "thresholds", "stats", "subsystems"):
        assert key in body
    m = client.get("/assets/manifest.json")
    assert m.status_code == 200
    for key in ("pump", "turbine", "map"):
        assert key in m.json()


def test_turbine_overhaul_and_air_reroute(sim_client):
    client, tmp = sim_client
    s = client.get("/sim/state").json()
    assert s["oxygen_pct"] == 100.0
    assert set(s["turbines"]) == {"TURB-1", "TURB-2"}
    for t in s["turbines"].values():
        for key in ("predicted_rul", "tier", "subsystem_scores", "contributions", "reasons", "recent_cycles",
                    "counterfactual_branched", "baseline_stalled"):
            assert key in t
    assert client.post("/sim/air-reroute", json={"source_line": "Z"}).status_code == 422
    assert client.post("/sim/turbines/TURB-9/overhaul").status_code == 400

    assert client.post("/sim/turbines/TURB-1/overhaul").status_code == 200
    assert client.post("/sim/turbines/TURB-1/overhaul").status_code == 400
    # TURB-1 sits on air line A, so rerouting from A loads the surviving line-B turbine
    r = client.post("/sim/air-reroute", json={"source_line": "A"})
    assert r.status_code == 200
    s = r.json()
    assert s["turbines"]["TURB-2"]["load_multiplier"] == 2.0
    rul_before = s["turbines"]["TURB-2"]["predicted_rul"]

    for _ in range(5):
        s = client.post("/sim/step", json={"force": False}).json()
    t1, t2 = s["turbines"]["TURB-1"], s["turbines"]["TURB-2"]
    assert t1["status"] == "online"
    assert t1["counterfactual_branched"] is True
    assert t1["predicted_rul"] > 100.0
    assert s["totals"]["prevented_stalls"] == 1
    assert t2["overdrive_ticks"] == 5
    assert t2["predicted_rul"] < rul_before

    header = (tmp / "shift_telemetry.csv").read_text().splitlines()[0]
    assert "oxygen_pct" in header and "turbines_online" in header


def test_turbine_inject_fault_drops_rul(sim_client):
    client, _ = sim_client
    r = client.post("/sim/turbines/TURB-2/inject")
    assert r.status_code == 200
    t = r.json()["turbines"]["TURB-2"]
    assert t["predicted_rul"] < 35.0
    assert t["tier"] in ("warning", "critical")
    assert client.post("/sim/turbines/TURB-9/inject").status_code == 400
