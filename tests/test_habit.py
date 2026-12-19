"""Tests for the Night 6 player habit predictor and Bonnie flanking."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from player_habit import (  # noqa: E402
    HABIT_CLASSES,
    HABIT_FEATURES,
    HabitTracker,
    PlayerHabitPredictor,
    build_dataset_from_csv,
    choose_bonnie_strategy,
    label_next_state,
)
from security_sim import SecuritySubsystem  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _snap(tick=1, active_view="office", active_cam="CAM_01",
          left_door_closed=False, right_door_closed=False):
    return {
        "tick": tick,
        "power_pct": 90.0,
        "room_temp_c": 24.0,
        "oxygen_pct": 95.0,
        "active_view": active_view,
        "active_cam": active_cam,
        "left_door_closed": left_door_closed,
        "right_door_closed": right_door_closed,
        "vent_door_closed": False,
        "n_flagged_pumps": 0,
        "n_flagged_turbines": 0,
        "unit1_loc": "CAM_03",
        "unit2_loc": "CAM_03",
    }


def _tracker_vector(tracker, snap):
    """Feed one snapshot to the tracker and return its feature vector."""
    return tracker.extract(snap)


def test_causal_habit_tracker_and_labels():
    assert len(HABIT_FEATURES) == 23
    assert HABIT_CLASSES == ["left_guarded", "left_exposed", "terminal_distracted"]

    assert label_next_state("office", "CAM_01", True, False) == (0, 1)
    assert label_next_state("office", "CAM_01", False, True) == (1, 0)
    assert label_next_state("terminal", "CAM_01", False, False) == (2, 1)
    assert label_next_state("cctv", "CAM_01", False, False) == (0, 1)

    tr = HabitTracker()
    v1 = _tracker_vector(tr, _snap(1, "office", "CAM_02", False, False))
    v2 = _tracker_vector(tr, _snap(2, "terminal", "CAM_02", False, False))
    v3 = _tracker_vector(tr, _snap(3, "office", "CAM_01", True, False))

    for v in (v1, v2, v3):
        v = np.asarray(v)
        assert v.shape == (23,)
        assert v.dtype == np.float32
        assert np.isfinite(v).all()

    # ticks_since_left_check is the last feature
    assert v2[-1] > v1[-1]
    assert v3[-1] == 0.0


def test_dataset_builder_zero_shift_leakage():
    X, y_left, y_right, groups, frame = build_dataset_from_csv(
        ROOT / "data" / "logs" / "player_sessions.csv"
    )
    assert len(X) >= 200
    assert X.shape[1] == 23
    assert np.isfinite(X).all()
    assert set(y_left.tolist()) == {0, 1, 2}
    assert set(y_right.tolist()) == {0, 1}
    assert len(np.unique(groups)) >= 10
    assert len(frame) == len(X)


def test_trained_habit_artifacts_and_online_partial_fit():
    habit_dir = ROOT / "models" / "habit"
    for name in ("habit_sgd.joblib", "right_sgd.joblib", "schema.json", "metadata.json"):
        assert (habit_dir / name).exists(), name

    figures = ROOT / "reports" / "figures"
    for name in (
        "habit_model_benchmark.png",
        "habit_confusion_and_importance.png",
        "habit_online_adaptation.png",
    ):
        assert (figures / name).exists(), name

    with open(habit_dir / "metadata.json", "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    assert meta["cv_results"]["SGD_Online"]["blindspot_roc_auc"] >= 0.85
    assert meta["cv_results"]["SGD_Online"]["macro_f1"] >= 0.70
    assert meta["cv_results"]["SGD_Right"]["right_roc_auc"] >= 0.85
    assert meta["latency"]["p95_ms"] < 15.0
    online = meta["online_adaptation"]["midshift_online_p_term"]
    static = meta["online_adaptation"]["midshift_static_p_term"]
    assert online[-1] > static[-1] + 0.30

    pred = PlayerHabitPredictor(ROOT / "models" / "habit")
    assert pred.loaded is True
    w_before = pred.left_clf.coef_.copy()

    pred.observe_and_predict(_snap(1, "office", "CAM_02", False, False), allow_online=True)
    pred.observe_and_predict(_snap(2, "terminal", "CAM_02", False, False), allow_online=True)
    assert pred.online_updates == 1
    assert np.linalg.norm(pred.left_clf.coef_ - w_before) > 1e-6

    pred.reset_shift()
    assert pred.online_updates == 0
    assert np.allclose(pred.left_clf.coef_, w_before)


def test_bonnie_strategy_mapping():
    assert choose_bonnie_strategy([0.2, 0.2, 0.6], 0.5) == "ambush"
    assert choose_bonnie_strategy([0.75, 0.2, 0.05], 0.70) == "flank_right"
    assert choose_bonnie_strategy([0.80, 0.15, 0.05], 0.20) == "stalk_hold"
    assert choose_bonnie_strategy([0.30, 0.55, 0.15], 0.20) == "pressure_left"


def test_security_sim_bonnie_flanking_and_toggle():
    sec = SecuritySubsystem(ROOT / "models" / "audio", habit_dir=ROOT / "models" / "habit")
    assert sec.habit_enabled is True
    assert len(sec.units["UNIT-02"]["routes"]) == 2

    sec.step(1, "00:10")
    sec.step(2, "00:20")
    assert sec.state()["habit"]["online_updates"] == 1

    sec.units["UNIT-02"]["phase"] = "observing"
    sec.units["UNIT-02"]["route_idx"] = 0
    sec.units["UNIT-02"]["route_pick"] = 0
    sec.habit_predictor.last_prediction["bonnie_strategy"] = "flank_right"

    assert sec._decide_action(sec.units["UNIT-02"], 5) == "reroute"
    assert sec.units["UNIT-02"]["policy_source"] == "habit_sgd"

    sec.set_habit_enabled(False)
    assert sec.habit_enabled is False


def test_habit_api_routes_and_503(monkeypatch, tmp_path):
    import app as app_module

    client = TestClient(app_module.app)

    r = client.get("/habit/schema")
    assert r.status_code == 200
    body = r.json()
    assert body["model_ready"] is True
    assert len(body["features"]) == 23
    assert "metadata" in body

    assert client.post("/sim/security/night", json={"night": 1}).status_code == 200

    r_off = client.post("/sim/security/habit", json={"enabled": False})
    assert r_off.status_code == 200
    assert r_off.json()["security"]["habit_enabled"] is False

    r_on = client.post("/sim/security/habit", json={"enabled": True})
    assert r_on.status_code == 200
    assert r_on.json()["security"]["habit_enabled"] is True

    monkeypatch.setattr(app_module, "M", tmp_path)
    assert client.get("/habit/schema").status_code == 503
