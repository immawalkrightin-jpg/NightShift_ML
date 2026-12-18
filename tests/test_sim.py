"""Tests for the /sim/* night-shift simulator API."""
import csv
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from app import app  # noqa: E402


@pytest.fixture
def sim_client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("INFERENCE_LOG", str(tmp_path / "inference_log.csv"))
    client = TestClient(app)
    assert client.post("/sim/security/night", json={"night": 1}).status_code == 200
    assert client.post("/sim/reset").status_code == 200
    yield client, tmp_path


def _state(client):
    r = client.get("/sim/state")
    assert r.status_code == 200
    return r.json()


def _step(client, n=1):
    for _ in range(n):
        assert client.post("/sim/step").status_code == 200
    return _state(client)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def test_initial_state(sim_client):
    client, _ = sim_client
    s = _state(client)
    for key in ("shift_id", "tick", "n_ticks", "clock", "status", "cause", "frozen",
                "room_temp_c", "thermal_warning", "throttle_pct", "cooling_pct",
                "production_score", "reroute_source_line", "pumps", "event_log",
                "totals", "blueprint"):
        assert key in s
    assert s["tick"] == 0
    assert s["room_temp_c"] == 22.0
    pumps = s["pumps"]
    assert set(pumps) == {"PUMP-A1", "PUMP-A2", "PUMP-B1", "PUMP-B2"}
    assert {p[5] for p in pumps} == {"A", "B"}
    for pump in pumps.values():
        assert 0.0 <= pump["failure_probability_24h"] <= 1.0
        assert len(pump["readings"]) == 24
        assert pump["contributions"]
        for c in pump["contributions"]:
            assert {"feature", "value", "shap", "direction"} <= set(c)
        assert pump["reasons"]


def test_freeze_and_force_step(sim_client):
    client, _ = sim_client
    assert client.post("/sim/freeze", json={"frozen": True}).status_code == 200
    assert client.post("/sim/step").status_code == 200
    assert _state(client)["tick"] == 0
    assert client.post("/sim/step", json={"force": True}).status_code == 200
    assert _state(client)["tick"] == 1


def test_throttle_validation_and_heat(sim_client):
    client, _ = sim_client
    assert client.post("/sim/throttle", json={"throttle_pct": 50}).status_code == 422

    def run(throttle):
        client.post("/sim/reset")
        assert client.post("/sim/throttle", json={"throttle_pct": throttle}).status_code == 200
        r = client.post("/sim/machines/PUMP-A1/replace", json={"comp": "comp1"})
        assert r.status_code == 200
        return _step(client, 3)["room_temp_c"]

    hot = run(100)
    cool = run(25)
    assert hot > 22.0
    assert cool < hot


def test_reroute_load_transfer_and_ml_strain(sim_client):
    client, _ = sim_client
    base = _state(client)["pumps"]["PUMP-B2"]["failure_probability_24h"]
    assert client.post("/sim/reroute", json={"source_line": "A"}).status_code == 200
    s = _state(client)
    assert s["reroute_source_line"] == "A"
    for pid in ("PUMP-B1", "PUMP-B2"):
        assert s["pumps"][pid]["load_multiplier"] == 2.0
    b2 = _step(client, 4)["pumps"]["PUMP-B2"]
    assert b2["overdrive_ticks"] == 4
    assert b2["failure_probability_24h"] > 0.5
    assert b2["failure_probability_24h"] > base
    assert b2["failure_mode"] == "overdrive_pressure"


def test_wrong_part_vs_right_part_counterfactual(sim_client):
    client, _ = sim_client
    # Wrong part
    assert client.post("/sim/machines/PUMP-A1/replace", json={"comp": "comp4"}).status_code == 200
    assert client.post("/sim/machines/PUMP-A1/replace", json={"comp": "comp4"}).status_code == 400
    s = _step(client, 4)
    assert s["totals"]["wrong_part_swaps"] == 1
    assert s["pumps"]["PUMP-A1"]["counterfactual_branched"] is False

    # Right part
    assert client.post("/sim/machines/PUMP-A1/replace", json={"comp": "comp1"}).status_code == 200
    s = _step(client, 4)
    a1 = s["pumps"]["PUMP-A1"]
    assert a1["status"] == "online"
    assert a1["counterfactual_branched"] is True
    assert a1["failure_probability_24h"] < 0.1
    assert s["totals"]["prevented_failures"] == 1


def test_inject_fault_and_external_logs(sim_client):
    client, tmp_path = sim_client
    before = _state(client)["pumps"]["PUMP-B2"]["failure_probability_24h"]
    r = client.post("/sim/inject", json={"pump_id": "PUMP-B2", "comp": "comp4"})
    assert r.status_code == 200
    after = _state(client)["pumps"]["PUMP-B2"]["failure_probability_24h"]
    assert after > 0.2
    assert after > before

    client.post("/sim/machines/PUMP-B2/replace", json={"comp": "comp4"})
    _step(client, 2)

    for name in ("maintenance_events.csv", "shift_telemetry.csv"):
        path = tmp_path / name
        assert path.exists(), name
        header, rows = _read_csv(path)
        assert header and all(h.strip() for h in header)
        assert len(rows) >= 1


def test_shift_completion_writes_summary(sim_client):
    client, tmp_path = sim_client
    shift_id = _state(client)["shift_id"]
    status = "running"
    for _ in range(36):
        assert client.post("/sim/step").status_code == 200
        status = _state(client)["status"]
        if status != "running":
            break
    assert status in ("survived", "failed")

    summary = tmp_path / "shift_summaries.jsonl"
    assert summary.exists()
    lines = [ln for ln in summary.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["shift_id"] == shift_id
