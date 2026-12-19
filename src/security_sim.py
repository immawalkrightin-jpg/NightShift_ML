"""Night-shift security subsystem: audio threat classifier, cameras, doors and animatronics."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

if __package__:
    from .audio_features import (SR, DURATION, GROUPS, TABULAR_FEATURES, SmallMelCNN, load_audio,
                                 extract_tabular_features, extract_log_mel, mel_preview_uint8, audio_reasons)
    from .rl_policy import RLPolicyBank
    from .player_habit import PlayerHabitPredictor
else:
    from audio_features import (SR, DURATION, GROUPS, TABULAR_FEATURES, SmallMelCNN, load_audio,
                                extract_tabular_features, extract_log_mel, mel_preview_uint8, audio_reasons)
    from rl_policy import RLPolicyBank
    from player_habit import PlayerHabitPredictor

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def _cam(cam_id, name, pos, look, unit_spot, map_xy, layer="floor", audio_only=False):
    return {"cam_id": cam_id, "name": name, "layer": layer, "pos": pos, "look": look,
            "unit_spot": unit_spot, "audio_only": audio_only, "map_xy": map_xy}


CAMERAS = {c["cam_id"]: c for c in (
    _cam("CAM_01", "LEFT HALL", [11.4, 1.45, -6.55], [4.5, -0.25, -4.4], [8.2, -0.82, -5.5], [0.35, 0.24]),
    _cam("CAM_02", "RIGHT HALL", [12.55, 1.45, 4.05], [4.5, -0.25, 2.5], [8.35, -0.82, 3.4], [0.35, 0.68]),
    _cam("CAM_03", "SHOW STAGE", [19.5, 1.45, 4.2], [19.5, 0.2, 8.6], [19.5, -0.82, 8.2], [0.66, 0.88]),
    _cam("CAM_04", "KITCHEN", [24.5, 1.35, 9.2], [16.5, -0.1, 5.5], [23.2, -0.82, 7.6], [0.86, 0.82],
         audio_only=True),
    _cam("CAM_05", "PIRATE COVE & HALL", [22.8, 1.45, -5.2], [16.5, 0.2, -9.8], [19.5, -0.82, -7.2], [0.74, 0.22]),
    _cam("CAM_06", "BACKROOM", [4.8, 1.45, 10.3], [3.1, -0.1, 8.2], [3.55, -0.82, 8.05], [0.16, 0.88]),
    _cam("CAM_07", "PRIZE CORNER", [11.2, 1.45, 10.2], [8.2, -0.1, 7.2], [9.2, -0.82, 7.8], [0.40, 0.88]),
    _cam("CAM_08", "PARTS & EAST", [29.2, 1.45, -2.8], [25.0, 0.0, 1.2], [26.8, -0.82, -0.5], [0.88, 0.48]),
    _cam("VENT_01", "OFFICE VENT", [6.90, 1.82, -1.61], [11.6, 2.38, -1.61], [9.6, 1.65, -1.61], [0.30, 0.46],
         layer="vent"),
    _cam("VENT_02", "WEST TRUNK", [12.62, 2.68, -9.20], [12.62, 2.55, 6.0], [12.62, 2.27, -1.61], [0.48, 0.46],
         layer="vent"),
    _cam("VENT_03", "SOUTH VENT", [28.60, 2.68, 8.75], [13.20, 2.55, 8.75], [21.0, 2.27, 8.75], [0.66, 0.84],
         layer="vent"),
    _cam("VENT_04", "MID-EAST VENT", [28.60, 2.68, 4.20], [19.00, 2.55, 4.20], [23.5, 2.27, 4.20], [0.74, 0.56],
         layer="vent"),
    _cam("VENT_05", "SIDE FLOOR DUCT", [3.53, -0.40, 2.15], [3.53, -0.45, 6.60], [3.53, -0.79, 4.6], [0.22, 0.82],
         layer="vent"),
)}

DOOR_SPOTS = {
    "LEFT_DOOR": [5.05, -0.82, -5.45],
    "RIGHT_DOOR": [5.05, -0.82, 3.35],
    "FRONT_VENT": [7.75, 1.45, -1.61],
    "SIDE_VENT": [3.53, -0.79, 3.00],
}


def _pos_of(u, loc):
    if loc == u["route"][0] and u.get("home_pos"):
        return list(u["home_pos"])
    if loc in CAMERAS:
        return list(CAMERAS[loc]["unit_spot"])
    return list(DOOR_SPOTS.get(loc, [0.0, -0.82, 0.0]))


def _is_vent(loc):
    return loc.startswith("VENT_") or loc in ("FRONT_VENT", "SIDE_VENT")


# Exact 58K-triangle solid-wall trimesh A* corner waypoints (0.36m+ clearance from every wall, counter, curtain).
EDGE_PATHS = {
    ("CAM_06", "VENT_05"): [[3.53, -0.79, 6.80]],
    ("VENT_05", "SIDE_VENT"): [],
    ("CAM_06", "VENT_03"): [[3.53, -0.79, 6.80], [3.53, 2.27, 6.80], [12.62, 2.27, 8.75]],
    ("VENT_03", "VENT_04"): [[29.15, 2.27, 8.75], [29.15, 2.27, 4.20]],
    ("VENT_04", "VENT_02"): [[18.95, 2.27, 4.20], [18.95, 2.27, -1.61]],
    ("VENT_03", "VENT_02"): [[12.62, 2.27, 8.75]],
    ("VENT_02", "VENT_01"): [[11.60, 2.27, -1.61], [10.40, 1.90, -1.61]],
    ("VENT_01", "FRONT_VENT"): [],
    ("CAM_07", "VENT_03"): [[11.70, -0.82, 8.00], [11.70, 2.27, 8.00], [12.62, 2.27, 8.75]],
    ("CAM_03", "CAM_08"): [[25.75, -0.82, 2.50]],
    ("CAM_03", "CAM_04"): [],
    ("CAM_04", "CAM_08"): [],
    ("CAM_08", "CAM_05"): [[24.85, -0.82, -5.30]],
    ("CAM_08", "CAM_02"): [[24.70, -0.82, 3.85]],
    ("CAM_03", "CAM_05"): [[16.75, -0.82, -0.80], [16.75, -0.82, -2.60]],
    ("CAM_05", "CAM_01"): [[11.35, -0.82, -5.90]],
    ("CAM_05", "CAM_02"): [[16.60, -0.82, -1.55], [16.60, -0.82, -0.65], [15.85, -0.82, 0.10], [11.05, -0.82, 2.95]],
    ("CAM_07", "CAM_02"): [[11.80, -0.82, 5.95], [12.10, -0.82, 5.95], [12.85, -0.82, 5.20], [11.65, -0.82, 3.70]],
    ("CAM_01", "LEFT_DOOR"): [],
    ("CAM_02", "RIGHT_DOOR"): [[7.35, -0.82, 3.65], [6.45, -0.82, 2.85]],
}


def _edge_polyline(u, src, dst):
    return [_pos_of(u, src)] + [list(p) for p in EDGE_PATHS.get((src, dst), [])] + [_pos_of(u, dst)]


def _sample_polyline(pts, t):
    t = min(1.0, max(0.0, float(t)))
    lengths = [float(np.linalg.norm(np.array(pts[i + 1], dtype=float) - np.array(pts[i], dtype=float)))
               for i in range(len(pts) - 1)]
    total = sum(lengths)
    if total <= 0.0:
        return [round(float(c), 3) for c in pts[0]]
    target = t * total
    acc = 0.0
    for i, seg in enumerate(lengths):
        if target <= acc + seg or i == len(lengths) - 1:
            f = 0.0 if seg <= 0.0 else min(1.0, max(0.0, (target - acc) / seg))
            a, b = pts[i], pts[i + 1]
            return [round(float(a[k] + (b[k] - a[k]) * f), 3) for k in range(3)]
        acc += seg
    return [round(float(c), 3) for c in pts[-1]]


def _make_unit(uid, name, asset_key, role, home_pos, dwell_ticks, routes, phase="observing", wake_tick=None,
               walk_ticks=3, active_from_night=1, init_observe=None):
    route, door = routes[0]
    return {"unit_id": uid, "name": name, "asset_key": asset_key, "role": role, "home_pos": home_pos,
            "routes": routes, "route_pick": 0, "route": list(route), "door": door, "route_idx": 0,
            "phase": phase, "dwell_ticks": dwell_ticks,
            "observe_left": dwell_ticks if init_observe is None else init_observe, "learned": False,
            "walk_ticks": walk_ticks,
            "walk_left": 0, "walk_progress": 0.0, "from_loc": route[0], "to_loc": route[0],
            "wake_tick": wake_tick, "ticks_at_door": 0, "base_cadence": dwell_ticks, "pressure": 0.0,
            "active_from_night": active_from_night, "feint_used": False, "last_decision": "hold",
            "hold_streak": 0, "policy_source": "heuristic", "q_values": {}}

INCIDENT_HEADER = ["timestamp_utc", "shift_id", "tick", "clock", "event", "unit_id", "location",
                   "ml_group", "ml_cue", "threat_prob", "door_closed", "power_pct"]
SESSION_HEADER = ["timestamp_utc", "shift_id", "tick", "clock", "power_pct", "room_temp_c", "oxygen_pct",
                  "active_view", "active_cam", "left_door_closed", "right_door_closed", "vent_door_closed",
                  "unit1_loc", "unit2_loc", "unit3_loc", "unit4_loc", "flagged_pumps", "flagged_turbines",
                  "player_action"]


class AudioThreatClassifier:
    def __init__(self, audio_dir):
        audio_dir = Path(audio_dir)
        self.schema = json.loads((audio_dir / "schema.json").read_text(encoding="utf-8"))
        self.mfcc = joblib.load(audio_dir / "mfcc_threat.joblib")
        self.cue = joblib.load(audio_dir / "cue_classifier.joblib")
        ckpt = torch.load(audio_dir / "mel_cnn.pt", map_location="cpu", weights_only=True)
        self.cnn = SmallMelCNN(n_classes=ckpt["n_classes"], dropout=ckpt["dropout"])
        self.cnn.load_state_dict(ckpt["state_dict"])
        self.cnn.eval()
        pool = json.loads((audio_dir / "audio_replay_pool.json").read_text(encoding="utf-8"))
        self.clips = pool["clips"]
        self.clip_by_id = {c["clip_id"]: c for c in self.clips}

    def classify(self, source, model_choice: str | None = None, check_silence: bool = False) -> dict:
        start = time.perf_counter()
        y, raw_rms = load_audio(source, sr=SR, duration=DURATION, normalize=True)
        raw_rms = float(raw_rms)
        use = model_choice or self.schema["winner"]
        th = self.schema["thresholds"]
        if check_silence and raw_rms < th["silence_rms"]:
            return {
                "predicted_group": "ambient_safe",
                "probabilities": {"ambient_safe": 1.0, "hallway_threat": 0.0, "office_noise": 0.0},
                "threat_probability": 0.0, "tier": "good",
                "top_cue": "silence", "top_cue_confidence": 1.0,
                "top_3_cues": [{"cue": "silence", "prob": 1.0}],
                "model_used": use, "raw_rms": round(raw_rms, 5), "is_silent": True,
                "preview_mel": [[0] * 48 for _ in range(32)],
                "reasons": ["Room audio below microphone noise floor (silence)."],
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            }
        feat = extract_tabular_features(y)
        mel = extract_log_mel(y)
        x_tab = np.array([[feat[f] for f in TABULAR_FEATURES]], dtype=np.float32)
        if use == "mel_cnn":
            x_mel = torch.as_tensor(np.asarray(mel), dtype=torch.float32)
            x_mel = x_mel.reshape(1, 1, *x_mel.shape[-2:])
            with torch.no_grad():
                probs = torch.softmax(self.cnn(x_mel), dim=1)[0].tolist()
        else:
            probs = self.mfcc.predict_proba(x_tab)[0]
        cue_probs = self.cue.predict_proba(x_tab)[0]
        top_3 = [{"cue": str(self.cue.classes_[i]), "prob": float(cue_probs[i])}
                 for i in np.argsort(cue_probs)[::-1][:3]]
        group = GROUPS[int(np.argmax(probs))]
        threat = float(1.0 - probs[0])
        tier = "critical" if threat >= th["critical"] else "warning" if threat >= th["warn"] else "good"
        reasons = audio_reasons(feat, self.schema["stats"], group, top_3[0]["cue"], top=3)
        return {
            "predicted_group": group,
            "probabilities": {g: float(p) for g, p in zip(GROUPS, probs)},
            "threat_probability": threat, "tier": tier,
            "top_cue": top_3[0]["cue"], "top_cue_confidence": top_3[0]["prob"], "top_3_cues": top_3,
            "model_used": use, "raw_rms": round(raw_rms, 5), "is_silent": False,
            "preview_mel": np.asarray(mel_preview_uint8(mel)).tolist(),
            "reasons": reasons,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }


class SecuritySubsystem:
    def __init__(self, audio_dir, log_dir=None, rl_dir=None, habit_dir=None):
        self.audio_dir = Path(audio_dir)
        self._log_dir = log_dir
        self.classifier = AudioThreatClassifier(audio_dir)
        self.rl_dir = Path(rl_dir) if rl_dir else (ROOT / "models" / "rl")
        self.rl_bank = RLPolicyBank(self.rl_dir) if self.rl_dir.exists() else None
        self.rl_enabled = bool(self.rl_bank and self.rl_bank.loaded_units)
        self.habit_dir = Path(habit_dir) if habit_dir else (ROOT / "models" / "habit")
        self.habit_predictor = PlayerHabitPredictor(self.habit_dir) if self.habit_dir.exists() else None
        self.habit_enabled = bool(self.habit_predictor and self.habit_predictor.loaded)
        self.reset()

    def reset(self, shift_id: str = "", night: int = 1):
        self.shift_id = shift_id
        self.night = max(1, min(4, int(night)))
        self.vent_snare = None
        self.pulse_cooldown = 0
        self.power_pct = self.min_power_pct = 100.0
        self.power_outage = False
        self.left_door_closed = self.right_door_closed = self.vent_door_closed = False
        self.active_view, self.active_cam = "office", "CAM_01"
        self.noise_aggression, self.emotion_modifier, self.emotion_label = 0.0, 1.0, "neutral"
        self.breached, self.breach_unit = False, None
        self.door_blocks = self.audio_scans = self.mic_alerts = self._scan_cursor = 0
        self.last_scan = self.last_mic = None
        self.chica_kitchen_heat = False
        self.foxy_slams = 0
        self.foxy_slam_side = "left"
        self.foxy_rampage = False
        self._habit_plant_ctx = {"room_temp_c": 22.0, "oxygen_pct": 100.0, "n_flagged_pumps": 0, "n_flagged_turbines": 0}
        if self.habit_predictor is not None:
            self.habit_predictor.reset_shift()
        self.units = {u["unit_id"]: u for u in (
            _make_unit("UNIT-01", "Freddy Fazbear", "unit1", "floor", [18.1, -0.82, 8.2], 4.0, [
                (["CAM_03", "CAM_08", "CAM_05", "CAM_02", "RIGHT_DOOR"], "right"),
            ], active_from_night=1, init_observe=4.0),
            _make_unit("UNIT-02", "Bonnie", "unit2", "floor", [20.9, -0.82, 8.2], 3.5, [
                (["CAM_03", "CAM_08", "CAM_05", "CAM_01", "LEFT_DOOR"], "left"),
                (["CAM_03", "CAM_08", "CAM_02", "RIGHT_DOOR"], "right"),
            ], active_from_night=1, init_observe=6.0),
            _make_unit("UNIT-05", "Chica", "unit5", "floor", [19.5, -0.82, 8.2], 3.5, [
                (["CAM_03", "CAM_04", "CAM_08", "CAM_02", "RIGHT_DOOR"], "right"),
            ], active_from_night=2, init_observe=7.5),
            _make_unit("UNIT-04", "Mangle", "unit4", "vent_only", [3.5, -0.82, 8.3], 3.5, [
                (["CAM_06", "VENT_03", "VENT_04", "VENT_02", "VENT_01", "FRONT_VENT"], "vent"),
                (["CAM_06", "VENT_05", "SIDE_VENT"], "vent"),
            ], active_from_night=3, init_observe=5.0),
            _make_unit("UNIT-03", "Lefty", "unit3", "hybrid", [9.2, -0.82, 7.8], 3.5, [
                (["CAM_07", "CAM_02", "RIGHT_DOOR"], "right"),
                (["CAM_07", "VENT_03", "VENT_02", "VENT_01", "FRONT_VENT"], "vent"),
            ], phase="deactivated", wake_tick=6, active_from_night=3, init_observe=3.5),
            _make_unit("UNIT-06", "Nightmare Foxy", "unit6", "sprinter", [16.5, -0.82, -9.8], 3.5, [
                (["CAM_05", "CAM_01", "LEFT_DOOR"], "left"),
                (["CAM_05", "CAM_02", "RIGHT_DOOR"], "right"),
            ], walk_ticks=1, active_from_night=4, init_observe=3.0),
        )}
        for u in self.units.values():
            if self.night < u["active_from_night"]:
                u["phase"] = "inactive"

    @staticmethod
    def _location(u) -> str:
        return u["route"][u["route_idx"]]

    def power_drain_per_tick(self) -> float:
        return (0.45
                + (0.65 if self.left_door_closed else 0.0)
                + (0.65 if self.right_door_closed else 0.0)
                + (0.65 if self.vent_door_closed else 0.0)
                + (0.25 if self.active_view == "cctv" else 0.0)
                + (0.15 if self.vent_snare else 0.0))

    def _foxy_route_pick(self, u, tick) -> int:
        """Route index Nightmare Foxy commits to once he has learned: prefer the open door."""
        left_c, right_c = self.left_door_closed, self.right_door_closed
        if left_c != right_c:
            for i, (_, door) in enumerate(u["routes"]):
                if not getattr(self, f"{door}_door_closed"):
                    return i
        if self.foxy_rampage:
            if self.foxy_slams > 0:
                return 0 if self.foxy_slam_side == "right" else 1
            return tick % 2
        return (tick + u["route_pick"]) % 2

    def _rl_context(self) -> dict:
        return {
            "power_pct": self.power_pct, "power_outage": self.power_outage,
            "left_door_closed": self.left_door_closed, "right_door_closed": self.right_door_closed,
            "vent_door_closed": self.vent_door_closed, "active_view": self.active_view,
            "active_cam": self.active_cam, "vent_snare": self.vent_snare,
            "noise_aggression": self.noise_aggression,
            "power_drain_per_tick": self.power_drain_per_tick(),
        }

    def set_rl_enabled(self, enabled: bool):
        self.rl_enabled = bool(enabled) and bool(self.rl_bank and self.rl_bank.loaded_units)

    def update_habit_context(self, room_temp_c: float, oxygen_pct: float,
                             n_flagged_pumps: int, n_flagged_turbines: int):
        self._habit_plant_ctx = {
            "room_temp_c": float(room_temp_c),
            "oxygen_pct": float(oxygen_pct),
            "n_flagged_pumps": int(n_flagged_pumps),
            "n_flagged_turbines": int(n_flagged_turbines),
        }

    def set_habit_enabled(self, enabled: bool):
        self.habit_enabled = bool(enabled) and bool(self.habit_predictor and self.habit_predictor.loaded)

    def _decide_action(self, u, tick) -> str:
        """Select action via trained CPU Double-DQN policy when loaded, else fallback heuristic."""
        if (self.rl_enabled and self.rl_bank is not None
                and self.rl_bank.has_policy(u["unit_id"])):
            action, q_vals, _ = self.rl_bank.act(u["unit_id"], u, self._rl_context(), tick)
            u["policy_source"] = "rl_dqn"
            u["q_values"] = q_vals
            return action
        if u["unit_id"] == "UNIT-02" and self.habit_enabled and self.habit_predictor is not None:
            u["policy_source"] = "habit_sgd"
            u["q_values"] = {}
            if u["phase"] == "walking":
                return "advance"
            at_door = u["phase"] == "at_door" or u["route_idx"] >= len(u["route"]) - 1
            if at_door:
                if getattr(self, f"{u['door']}_door_closed"):
                    closed_doors = (int(self.left_door_closed) + int(self.right_door_closed)
                                    + int(self.vent_door_closed))
                    if not u["feint_used"] and (closed_doors >= 2 or self.power_pct < 75.0):
                        return "feint"
                    return "retreat"
                return "advance"
            strat = self.habit_predictor.last_prediction.get("bonnie_strategy", "pressure_left")
            if strat == "flank_right" and u["route_idx"] in (0, 1) and u["route_pick"] == 0:
                return "reroute"
            if strat in ("ambush", "pressure_left") and u["route_idx"] in (0, 1) and u["route_pick"] == 1:
                return "reroute"
            if strat == "stalk_hold" and u["route_idx"] == len(u["route"]) - 2 and int(u.get("hold_streak", 0)) < 2:
                return "hold"
            return "advance"
        u["policy_source"] = "heuristic"
        u["q_values"] = {}
        if u["phase"] == "walking":
            return "advance"
        at_door = u["phase"] == "at_door" or u["route_idx"] >= len(u["route"]) - 1
        if at_door:
            if getattr(self, f"{u['door']}_door_closed"):
                if u["unit_id"] == "UNIT-06":
                    return "retreat"
                closed_doors = (int(self.left_door_closed) + int(self.right_door_closed)
                                + int(self.vent_door_closed))
                if not u["feint_used"] and (closed_doors >= 2 or self.power_pct < 75.0):
                    return "feint"
                return "retreat"
            return "advance"
        if u["unit_id"] == "UNIT-06" and u["route_idx"] == 0:
            if not u["learned"]:
                return "advance"
            return "reroute" if self._foxy_route_pick(u, tick) != u["route_pick"] else "advance"
        if (u["unit_id"] == "UNIT-01" and self.active_view == "cctv"
                and self.active_cam == self._location(u)):
            return "hold"
        nxt = u["route"][u["route_idx"] + 1] if u["route_idx"] < len(u["route"]) - 1 else None
        if nxt is not None and nxt == self.vent_snare:
            return "reroute"
        if (u["route_idx"] == 0 and len(u["routes"]) > 1
                and (tick + u["route_pick"]) % len(u["routes"]) != u["route_pick"]):
            return "reroute"
        return "advance"

    def set_night(self, night: int):
        if night not in (1, 2, 3, 4):
            raise ValueError(f"Unknown night: {night}")
        self.reset(self.shift_id, night=night)

    def set_vent_snare(self, cam_id: str | None):
        if not cam_id:
            self.vent_snare = None
            return
        if cam_id not in ("VENT_02", "VENT_03", "VENT_04"):
            raise ValueError(f"Vent snare cannot be placed at: {cam_id}")
        self.vent_snare = cam_id

    def trigger_pulse(self, cam_id: str, tick: int, clock: str) -> dict:
        if cam_id not in CAMERAS or CAMERAS[cam_id]["layer"] != "floor":
            raise ValueError(f"Sonic pulse requires a floor camera: {cam_id}")
        if self.power_outage or self.power_pct < 1.5:
            raise ValueError("Insufficient power for sonic pulse")
        if self.pulse_cooldown > 0:
            raise ValueError(f"Pulse recharging ({self.pulse_cooldown} ticks left)")
        self.power_pct = max(0.0, self.power_pct - 1.0)
        self.min_power_pct = min(self.min_power_pct, self.power_pct)
        self.pulse_cooldown = 3
        repelled = []
        for uid, u in self.units.items():
            if u["phase"] in ("inactive", "deactivated"):
                continue
            if self._location(u) == cam_id or (u["phase"] == "walking" and u["to_loc"] == cam_id):
                u["route_idx"] = max(0, u["route_idx"] - 1)
                arrived = self._location(u)
                u.update(phase="observing", from_loc=arrived, to_loc=arrived, walk_left=0, walk_progress=0.0,
                         observe_left=u["dwell_ticks"], feint_used=False, last_decision="repelled")
                repelled.append(uid)
        self._log_incident(tick, clock, "camera_pulse", repelled[0] if repelled else "", cam_id)
        return {"cam_id": cam_id, "repelled": repelled, "cooldown": self.pulse_cooldown}

    def step(self, tick: int, clock: str) -> list[tuple]:
        events = []

        def emit(action, uid, loc, closed):
            self._log_incident(tick, clock, action, uid, loc, door_closed=closed)
            events.append((action, uid, loc))

        self.pulse_cooldown = max(0, self.pulse_cooldown - 1)
        self.power_pct = min(100.0, max(0.0, self.power_pct - self.power_drain_per_tick()))
        self.min_power_pct = min(self.min_power_pct, self.power_pct)
        if self.power_pct <= 0.0:
            self.power_outage = True
            self.left_door_closed = self.right_door_closed = self.vent_door_closed = False

        if self.night == 4 and tick >= 24 and not self.foxy_rampage:
            self.foxy_rampage = True
            u6 = self.units["UNIT-06"]
            u6["learned"] = True
            u6["dwell_ticks"] = 1.2
            if u6["phase"] == "observing":
                u6["observe_left"] = min(u6["observe_left"], 1.0)
            emit("foxy_rampage_start", "UNIT-06", self._location(u6), "")

        if self.habit_enabled and self.habit_predictor is not None:
            ctx = self._habit_plant_ctx
            self.habit_predictor.observe_and_predict({
                "tick": tick, "power_pct": self.power_pct,
                "room_temp_c": ctx["room_temp_c"], "oxygen_pct": ctx["oxygen_pct"],
                "active_view": self.active_view, "active_cam": self.active_cam,
                "left_door_closed": self.left_door_closed,
                "right_door_closed": self.right_door_closed,
                "vent_door_closed": self.vent_door_closed,
                "n_flagged_pumps": ctx["n_flagged_pumps"],
                "n_flagged_turbines": ctx["n_flagged_turbines"],
                "unit1_loc": self._location(self.units["UNIT-01"]),
                "unit2_loc": self._location(self.units["UNIT-02"]),
            }, allow_online=True)

        for uid, u in self.units.items():
            phase = u["phase"]
            if phase == "inactive":
                continue
            loc = self._location(u)
            if phase == "deactivated":
                if (u["wake_tick"] is not None and tick >= u["wake_tick"]) or self.noise_aggression >= 0.8:
                    u["phase"] = "activating"
                    emit("unit_activate", uid, loc, "")
                continue
            if phase == "activating":
                u["phase"] = "observing"
                u["observe_left"] = 1.5
                continue
            action = self._decide_action(u, tick)
            u["last_decision"] = action
            if action != "hold":
                u["hold_streak"] = 0
            if phase == "at_door" or u["route_idx"] == len(u["route"]) - 1:
                closed = getattr(self, f"{u['door']}_door_closed")
                if closed and not self.power_outage:
                    if action == "feint":
                        u["feint_used"] = True
                        emit("door_feint", uid, loc, closed)
                        continue
                    u["feint_used"] = False
                    slammed_door = u["door"]
                    u["route_pick"] = (u["route_pick"] + 1) % len(u["routes"])
                    nxt_route, nxt_door = u["routes"][u["route_pick"]]
                    u["route"], u["door"] = list(nxt_route), nxt_door
                    retreat_idx = 0 if uid == "UNIT-06" else (1 if len(u["route"]) > 2 else 0)
                    u.update(route_idx=retreat_idx, phase="observing", observe_left=u["dwell_ticks"],
                             walk_left=0, walk_progress=0.0, from_loc=u["route"][retreat_idx],
                             to_loc=u["route"][retreat_idx], ticks_at_door=0, pressure=0.0)
                    self.door_blocks += 1
                    if uid == "UNIT-06":
                        self.power_pct = max(0.0, self.power_pct - 2.0)
                        self.min_power_pct = min(self.min_power_pct, self.power_pct)
                        self.foxy_slams += 1
                        u["learned"] = True
                        self.foxy_slam_side = slammed_door
                        emit("foxy_door_slam", uid, loc, closed)
                    emit("door_block", uid, loc, closed)
                elif uid == "UNIT-06" or u["ticks_at_door"] >= 1:
                    self.breached, self.breach_unit = True, uid
                    emit("security_breach", uid, loc, closed)
                else:
                    u["ticks_at_door"] = 1
                    emit("doorway_alert", uid, loc, closed)
            elif phase == "walking":
                u["walk_left"] -= 1
                if u["walk_left"] <= 0:
                    u["route_idx"] += 1
                    arrived = self._location(u)
                    if uid == "UNIT-06" and u["route_idx"] < len(u["route"]) - 1:
                        nxt = u["route"][u["route_idx"] + 1]
                        u.update(phase="walking", from_loc=arrived, to_loc=nxt, walk_left=u["walk_ticks"],
                                 walk_progress=0.0, feint_used=False)
                        emit("unit_walk", uid, nxt, "")
                        continue
                    u["from_loc"] = arrived
                    u["to_loc"] = arrived
                    u["walk_left"] = 0
                    u["walk_progress"] = 0.0
                    u["feint_used"] = False
                    u["phase"] = "at_door" if u["route_idx"] == len(u["route"]) - 1 else "observing"
                    u["observe_left"] = u["dwell_ticks"]
                    emit("unit_advance", uid, arrived, "")
                else:
                    u["walk_progress"] = round(1.0 - (u["walk_left"] / max(1, u["walk_ticks"])), 3)
            elif phase == "observing":
                if action == "hold":
                    u["hold_streak"] = int(u.get("hold_streak", 0)) + 1
                    continue
                u["hold_streak"] = 0
                decay = (1.0 + 0.5 * self.noise_aggression) * self.emotion_modifier
                if self.power_pct < 35.0:
                    decay *= 1.25
                if (uid == "UNIT-02" and self.habit_enabled and self.habit_predictor is not None
                        and self.habit_predictor.last_prediction.get("bonnie_strategy") == "ambush"):
                    decay *= 1.60
                u["observe_left"] -= decay
                if u["observe_left"] <= 0.0 and u["route_idx"] < len(u["route"]) - 1:
                    nxt = u["route"][u["route_idx"] + 1]
                    occupied_nxt = any(
                        other_id != uid and o["phase"] not in ("inactive", "deactivated")
                        and (self._location(o) == nxt or (o["phase"] == "walking" and o["to_loc"] == nxt))
                        for other_id, o in self.units.items()
                    )
                    if occupied_nxt and nxt != "CAM_03":
                        u["observe_left"] = 1.0
                        continue
                    if action == "reroute":
                        if nxt == self.vent_snare:
                            u["route_pick"] = (u["route_pick"] + 1) % len(u["routes"])
                            u["route"], u["door"] = (list(u["routes"][u["route_pick"]][0]),
                                                     u["routes"][u["route_pick"]][1])
                            emit("snare_block", uid, nxt, "")
                            first = u["route"][0]
                            u.update(route_idx=0, phase="observing", observe_left=u["dwell_ticks"],
                                     from_loc=first, to_loc=first, walk_left=0, walk_progress=0.0,
                                     feint_used=False)
                            continue
                        pick = (self._foxy_route_pick(u, tick) if uid == "UNIT-06"
                                else (u["route_pick"] + 1) % len(u["routes"]))
                        u["route_pick"] = pick
                        u["route"], u["door"] = list(u["routes"][pick][0]), u["routes"][pick][1]
                        nxt = u["route"][min(u["route_idx"] + 1, len(u["route"]) - 1)]
                        if nxt == self.vent_snare:
                            emit("snare_block", uid, nxt, "")
                            u["observe_left"] = u["dwell_ticks"]
                            continue
                    cur = self._location(u)
                    u.update(phase="walking", from_loc=cur, to_loc=nxt, walk_left=u["walk_ticks"],
                             walk_progress=0.0, observe_left=u["dwell_ticks"], feint_used=False)
                    emit("unit_walk", uid, nxt, "")

        u5 = self.units["UNIT-05"]
        self.chica_kitchen_heat = (u5["phase"] == "observing" and self._location(u5) == "CAM_04")
        if self.chica_kitchen_heat:
            emit("chica_kitchen_sabotage", "UNIT-05", "CAM_04", "")

        self.noise_aggression = max(0.0, self.noise_aggression - 0.35)
        return events

    def set_door(self, side: str, closed: bool):
        if side not in ("left", "right", "vent"):
            raise ValueError(f"Unknown door side: {side}")
        if closed and self.power_outage:
            raise ValueError("Cannot close doors during power outage")
        setattr(self, f"{side}_door_closed", bool(closed))

    def set_view(self, view: str):
        if view not in ("office", "cctv", "terminal"):
            raise ValueError(f"Unknown view: {view}")
        self.active_view = view

    def set_camera(self, cam_id: str):
        if cam_id not in CAMERAS:
            raise ValueError(f"Unknown camera: {cam_id}")
        self.active_cam = cam_id

    def set_emotion_modifier(self, mod: float, label: str = "neutral"):
        mod = float(mod)
        if np.isnan(mod):
            raise ValueError("Emotion modifier must be a number")
        self.emotion_modifier = min(1.8, max(0.5, mod))
        self.emotion_label = str(label)

    def scan_camera(self, cam_id: str, tick: int, clock: str) -> dict:
        if cam_id not in CAMERAS:
            raise ValueError(f"Unknown camera: {cam_id}")
        adj_door = {"CAM_01": "LEFT_DOOR", "CAM_02": "RIGHT_DOOR", "VENT_01": "FRONT_VENT",
                    "VENT_05": "SIDE_VENT"}.get(cam_id)
        present = [uid for uid, u in self.units.items()
                   if u["phase"] != "inactive"
                   and (self._location(u) == cam_id
                        or (u["phase"] == "walking" and u["to_loc"] == cam_id)
                        or (adj_door and self._location(u) == adj_door))]
        group = "hallway_threat" if present else "ambient_safe"
        pool = [c for c in self.classifier.clips if c["true_group"] == group]
        if not pool:
            raise ValueError(f"No replay clips for group: {group}")
        clip = pool[self._scan_cursor % len(pool)]
        self._scan_cursor += 1
        res = self.classifier.classify(self.audio_dir / clip["wav_file"])
        res.update(cam_id=cam_id, clip_id=clip["clip_id"], clip_url=f"/sim/audio/clip/{clip['clip_id']}",
                   unit_detected=bool(present))
        self.last_scan = res
        self.audio_scans += 1
        self._log_incident(tick, clock, "camera_scan", present[0] if present else "", cam_id,
                           res["predicted_group"], res["top_cue"], round(res["threat_probability"], 4))
        return res

    def process_mic_audio(self, wav_bytes: bytes, tick: int, clock: str) -> dict:
        res = self.classifier.classify(wav_bytes, check_silence=True)
        th = self.classifier.schema["thresholds"]
        lured_unit = None
        if not res["is_silent"] and res["threat_probability"] >= th["warn"]:
            self.noise_aggression = min(2.5, self.noise_aggression + 0.8)
            self.mic_alerts += 1
            location = ""
            if res["threat_probability"] >= th["critical"]:
                awake = [u for u in self.units.values()
                         if u["phase"] in ("activating", "observing", "walking")
                         and u["route_idx"] < len(u["route"]) - 1]
                sleeping = [u for u in self.units.values() if u["phase"] == "deactivated"]
                if awake:
                    u = max(awake, key=lambda item: item["route_idx"])
                    u["route_idx"] += 1
                    arrived = self._location(u)
                    u.update(from_loc=arrived, to_loc=arrived, walk_left=0, walk_progress=0.0,
                             observe_left=u["dwell_ticks"], ticks_at_door=0,
                             phase="at_door" if u["route_idx"] == len(u["route"]) - 1 else "observing")
                    lured_unit, location = u["unit_id"], arrived
                elif sleeping:
                    u = sleeping[0]
                    u["phase"] = "activating"
                    lured_unit, location = u["unit_id"], self._location(u)
            self._log_incident(tick, clock, "mic_lure", lured_unit or "", location,
                               res["predicted_group"], res["top_cue"], round(res["threat_probability"], 4))
        res["lured_unit"] = lured_unit
        self.last_mic = res
        return res

    def inject_threat(self, unit_id: str, tick: int, clock: str):
        if unit_id not in self.units:
            raise ValueError(f"Unknown unit: {unit_id}")
        u = self.units[unit_id]
        if u["phase"] in ("deactivated", "inactive"):
            u["phase"] = "observing"
        corridor = len(u["route"]) - 2
        if u["route_idx"] < corridor:
            u["route_idx"] = corridor
            u["phase"] = "observing"
        else:
            u["route_idx"] = corridor + 1
            u["phase"] = "at_door"
        arrived = self._location(u)
        u.update(from_loc=arrived, to_loc=arrived, walk_left=0, walk_progress=0.0,
                 observe_left=u["dwell_ticks"], ticks_at_door=0)
        self._log_incident(tick, clock, "inject_threat", unit_id, self._location(u))

    def clip_path(self, clip_id: str) -> Path:
        clip = self.classifier.clip_by_id.get(clip_id)
        if clip is None:
            raise ValueError(f"Unknown clip: {clip_id}")
        return self.audio_dir / clip["wav_file"]

    def _append_csv(self, filename: str, header: list, row: list):
        try:
            log_dir = Path(os.environ.get("LOG_DIR") or self._log_dir or str(ROOT / "data" / "logs"))
            log_dir.mkdir(parents=True, exist_ok=True)
            path = log_dir / filename
            new_file = not path.exists() or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if new_file:
                    writer.writerow(header)
                writer.writerow(row)
        except OSError:
            pass

    def _log_incident(self, tick, clock, event, unit_id="", location="", ml_group="", ml_cue="",
                      threat_prob="", door_closed=""):
        self._append_csv("security_incidents.csv", INCIDENT_HEADER, [
            datetime.now(timezone.utc).isoformat(), self.shift_id, tick, clock, event, unit_id,
            location, ml_group, ml_cue, threat_prob, door_closed, round(self.power_pct, 2)])

    def log_player_snapshot(self, tick, clock, room_temp_c, oxygen_pct, flagged_pumps, flagged_turbines,
                            player_action):
        def flat(value):
            return ";".join(map(str, value)) if isinstance(value, (list, tuple, set)) else value

        self._append_csv("player_sessions.csv", SESSION_HEADER, [
            datetime.now(timezone.utc).isoformat(), self.shift_id, tick, clock, round(self.power_pct, 2),
            room_temp_c, oxygen_pct, self.active_view, self.active_cam, self.left_door_closed,
            self.right_door_closed, self.vent_door_closed, self._location(self.units["UNIT-01"]),
            self._location(self.units["UNIT-02"]), self._location(self.units["UNIT-03"]),
            self._location(self.units["UNIT-04"]), flat(flagged_pumps), flat(flagged_turbines), player_action])

    def state(self) -> dict:
        keys = ("power_pct", "min_power_pct", "power_outage", "left_door_closed", "right_door_closed",
                "vent_door_closed", "active_view", "active_cam", "noise_aggression", "emotion_modifier",
                "emotion_label", "breached", "breach_unit", "door_blocks", "audio_scans", "mic_alerts",
                "last_scan", "last_mic", "night", "vent_snare", "pulse_cooldown",
                "chica_kitchen_heat", "foxy_slams", "foxy_slam_side", "foxy_rampage")
        units = {}
        room_counts: dict[str, int] = {}
        for uid, u in self.units.items():
            loc = self._location(u)
            walking = u["phase"] == "walking"
            if walking:
                poly = _edge_polyline(u, u["from_loc"], u["to_loc"])
                world_pos = _sample_polyline(poly, u["walk_progress"])
            else:
                poly = [_pos_of(u, loc)]
                world_pos = list(poly[0])
                if u["phase"] != "inactive" and loc != "CAM_03" and not _is_vent(loc):
                    slot = room_counts.get(loc, 0)
                    room_counts[loc] = slot + 1
                    if slot > 0:
                        off = (0.95 if slot % 2 == 1 else -0.95) * ((slot + 1) // 2)
                        world_pos[0] = round(world_pos[0] + off, 3)
                        poly = [world_pos]
            units[uid] = {**{k: v for k, v in u.items() if k != "routes"}, "route": list(u["route"]),
                          "location": loc, "at_door": u["route_idx"] == len(u["route"]) - 1,
                          "world_pos": world_pos, "walk_path": poly, "last_decision": u["last_decision"],
                          "active_from_night": u["active_from_night"], "target_pos": _pos_of(u, u["to_loc"]),
                          "in_vent": _is_vent(loc) or (walking and _is_vent(u["to_loc"]))}
        return {**{k: getattr(self, k) for k in keys},
                "power_pct": round(self.power_pct, 2), "min_power_pct": round(self.min_power_pct, 2),
                "noise_aggression": round(self.noise_aggression, 2),
                "power_drain_per_tick": round(self.power_drain_per_tick(), 2), "cameras": CAMERAS, "units": units,
                "audio_model_winner": self.classifier.schema["winner"], "clip_count": len(self.classifier.clips),
                "rl_enabled": self.rl_enabled,
                "rl_units": self.rl_bank.loaded_units if self.rl_bank else [],
                "habit_enabled": self.habit_enabled,
                "habit": dict(self.habit_predictor.last_prediction) if self.habit_predictor is not None else None}
