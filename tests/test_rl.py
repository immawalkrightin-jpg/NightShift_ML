"""Unit and integration tests for v4.5 RL Planning Brains (Freddy, Lefty, Mangle Double-DQN)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from app import app  # noqa: E402
from rl_env import NightShiftRLEnv  # noqa: E402
from rl_policy import (  # noqa: E402
    ACT_DIM, ACTION_TO_IDX, OBS_DIM, RL_ACTIONS, RL_FEATURES, RL_UNITS,
    RLPolicyBank, extract_rl_obs, legal_action_mask,
)
from train_rl import TEST_SEEDS, TRAIN_EPISODES, VAL_SEEDS  # noqa: E402

RL_DIR = ROOT / "models" / "rl"
FIG_DIR = ROOT / "reports" / "figures"


@pytest.fixture
def sim_client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("INFERENCE_LOG", str(tmp_path / "inference_log.csv"))
    with TestClient(app) as client:
        assert client.post("/sim/security/night", json={"night": 1}).status_code == 200
        assert client.post("/sim/reset").status_code == 200
        yield client


def test_rl_obs_and_action_mask_safety():
    env = NightShiftRLEnv("UNIT-04", seed=7)
    obs, mask = env.reset(guard_type="snare_specialist", seed=7)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert np.isfinite(obs).all() and obs.min() >= 0.0 and obs.max() <= 1.0
    assert mask.shape == (ACT_DIM,) and mask.any()

    # Walking forces advance only
    env.u["phase"] = "walking"
    m_walk = legal_action_mask(env.u, env.sec_ctx())
    assert m_walk[ACTION_TO_IDX["advance"]] and m_walk.sum() == 1

    # Closed door allows feint + retreat when feint unused, retreat only once used
    env.u["phase"] = "at_door"
    env.u["route_idx"] = len(env.u["route"]) - 1
    env.u["feint_used"] = False
    env.vent_door_closed = True
    m_closed = legal_action_mask(env.u, env.sec_ctx())
    assert m_closed[ACTION_TO_IDX["feint"]] and m_closed[ACTION_TO_IDX["retreat"]]
    env.u["feint_used"] = True
    m_used = legal_action_mask(env.u, env.sec_ctx())
    assert not m_used[ACTION_TO_IDX["feint"]] and m_used[ACTION_TO_IDX["retreat"]]

    # Hold streak >= 2 disables hold to prevent stalling
    env.u["phase"] = "observing"
    env.u["route_idx"] = 0
    env.u["hold_streak"] = 2
    env.vent_snare = None
    m_nohold = legal_action_mask(env.u, env.sec_ctx())
    assert not m_nohold[ACTION_TO_IDX["hold"]] and m_nohold[ACTION_TO_IDX["advance"]]

    # Active snare on next node blocks direct advance and enables reroute
    env.u["route"] = list(env.spec["routes"][0][0])
    env.u["route_pick"] = 0
    env.vent_snare = env.u["route"][1]
    m_snare = legal_action_mask(env.u, env.sec_ctx())
    assert not m_snare[ACTION_TO_IDX["advance"]] and m_snare[ACTION_TO_IDX["reroute"]]


def test_rl_env_determinism_and_seed_disjointness():
    train_seeds = set(range(1000, 1000 + TRAIN_EPISODES))
    val_set, test_set = set(VAL_SEEDS), set(TEST_SEEDS)
    assert train_seeds.isdisjoint(val_set)
    assert train_seeds.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    e1, e2 = NightShiftRLEnv("UNIT-03", seed=99), NightShiftRLEnv("UNIT-03", seed=99)
    o1, m1 = e1.reset(guard_type="balanced_guard", seed=99)
    o2, m2 = e2.reset(guard_type="balanced_guard", seed=99)
    assert np.allclose(o1, o2) and np.array_equal(m1, m2)
    r1 = e1.step(int(np.argmax(m1)))
    r2 = e2.step(int(np.argmax(m2)))
    assert np.allclose(r1[0], r2[0]) and r1[2] == r2[2] and r1[3] == r2[3]


def test_rl_artifacts_and_benchmark_quality():
    schema = json.loads((RL_DIR / "schema.json").read_text(encoding="utf-8"))
    meta = json.loads((RL_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert list(schema["features"]) == list(RL_FEATURES)
    assert list(schema["actions"]) == list(RL_ACTIONS)
    assert meta["vram_mb"] == 0
    assert meta["p95_inference_ms"] < 10.0

    for slug in ("freddy", "lefty", "mangle"):
        assert (RL_DIR / f"{slug}_dqn.pt").exists()
    for fig in ("rl_learning_curves.png", "rl_policy_comparison.png", "rl_qvalue_strategy_map.png"):
        assert (FIG_DIR / fig).exists() and (FIG_DIR / fig).stat().st_size > 10_000

    dqn_rewards, heur_rewards = [], []
    for uid in RL_UNITS:
        u_eval = meta["units"][uid]
        assert u_eval["dqn"]["mean_reward"] > u_eval["random"]["mean_reward"]
        assert u_eval["dqn"]["win_rate"] > u_eval["random"]["win_rate"]
        assert u_eval["dqn"]["mean_reward"] >= u_eval["heuristic"]["mean_reward"] - 1.0
        dqn_rewards.append(u_eval["dqn"]["mean_reward"])
        heur_rewards.append(u_eval["heuristic"]["mean_reward"])
    assert sum(dqn_rewards) / len(dqn_rewards) > sum(heur_rewards) / len(heur_rewards) + 2.0


def test_rl_policy_bank_live_inference():
    bank = RLPolicyBank(RL_DIR)
    assert bank.loaded_units == sorted(RL_UNITS)
    for uid in RL_UNITS:
        env = NightShiftRLEnv(uid, seed=12)
        env.reset(guard_type="balanced_guard", seed=12)
        mask = env.legal_mask()
        act, q_vals, ms = bank.act(uid, env.u, env.sec_ctx(), env.tick)
        assert act in RL_ACTIONS and mask[ACTION_TO_IDX[act]]
        assert q_vals and all(np.isfinite(v) for v in q_vals.values())
        assert ms < 25.0


def test_rl_strategic_intelligence_sanity():
    bank = RLPolicyBank(RL_DIR)
    # Mangle at CAM_06 facing a snare on VENT_02 ahead on Route 0 should strongly prefer rerouting to Side Duct
    env_m = NightShiftRLEnv("UNIT-04", seed=1)
    env_m.reset(guard_type="snare_specialist", seed=1)
    env_m.u["route_pick"] = 0
    env_m.u["route"] = list(env_m.spec["routes"][0][0])
    env_m.u["route_idx"] = 0
    env_m.u["phase"] = "observing"
    env_m.vent_snare = "VENT_02"
    act_m, q_m, _ = bank.act("UNIT-04", env_m.u, env_m.sec_ctx(), tick=4)
    assert act_m == "reroute", f"Expected Mangle to reroute around VENT_02 snare, got {act_m} ({q_m})"

    # Lefty at CAM_07 should assign higher Vent-vs-Floor Q-advantage when Right Door is closed & Vent clear
    # than when Right Door is open & Vent is snared
    env_l = NightShiftRLEnv("UNIT-03", seed=2)
    env_l.reset(guard_type="door_camper", seed=2)
    env_l.u["route_pick"] = 0
    env_l.u["route"] = list(env_l.spec["routes"][0][0])
    env_l.u["door"] = "right"
    env_l.u["route_idx"] = 0
    env_l.u["phase"] = "observing"

    env_l.right_door_closed = True
    env_l.vent_snare = None
    _, q_vent_good, _ = bank.act("UNIT-03", env_l.u, env_l.sec_ctx(), tick=5)
    adv_vent_good = q_vent_good["reroute"] - q_vent_good["advance"]

    env_l.right_door_closed = False
    env_l.vent_snare = "VENT_03"
    _, q_floor_good, _ = bank.act("UNIT-03", env_l.u, env_l.sec_ctx(), tick=5)
    adv_floor_good = q_floor_good["reroute"] - q_floor_good["advance"]
    assert adv_vent_good > adv_floor_good


def test_rl_api_schema_and_live_toggle(sim_client):
    client = sim_client
    r = client.get("/rl/schema")
    assert r.status_code == 200
    body = r.json()
    assert {"features", "actions", "units", "metadata"} <= body.keys()

    # Switch to Night 3 so Freddy, Lefty, and Mangle are all active
    n3 = client.post("/sim/security/night", json={"night": 3})
    assert n3.status_code == 200
    sec = n3.json()["security"]
    assert sec["rl_enabled"] is True
    assert sec["rl_units"] == sorted(RL_UNITS)

    # Step 2 ticks and verify Freddy and Mangle use live rl_dqn with Q-values
    for _ in range(2):
        assert client.post("/sim/step").status_code == 200
    sec = client.get("/sim/state").json()["security"]
    assert sec["units"]["UNIT-01"]["policy_source"] == "rl_dqn"
    assert sec["units"]["UNIT-04"]["policy_source"] == "rl_dqn"
    assert isinstance(sec["units"]["UNIT-01"]["q_values"], dict) and sec["units"]["UNIT-01"]["q_values"]

    # Toggle RL off -> falls back cleanly to heuristic
    off = client.post("/sim/security/rl", json={"enabled": False})
    assert off.status_code == 200 and off.json()["security"]["rl_enabled"] is False
    assert client.post("/sim/step").status_code == 200
    sec_h = client.get("/sim/state").json()["security"]
    assert sec_h["units"]["UNIT-01"]["policy_source"] == "heuristic"

    # Toggle RL back on
    on = client.post("/sim/security/rl", json={"enabled": True})
    assert on.status_code == 200 and on.json()["security"]["rl_enabled"] is True
