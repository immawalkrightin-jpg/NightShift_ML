"""Night-shift security subsystem: audio threat classifier, cameras, doors and animatronics."""
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

if __package__:
    from .audio_features import (SR, DURATION, GROUPS, TABULAR_FEATURES, SmallMelCNN, load_audio,
                                 extract_tabular_features, extract_log_mel, mel_preview_uint8, audio_reasons)
else:
    from audio_features import (SR, DURATION, GROUPS, TABULAR_FEATURES, SmallMelCNN, load_audio,
                                extract_tabular_features, extract_log_mel, mel_preview_uint8, audio_reasons)

ROOT = Path(__file__).resolve().parents[1]


def _cam(cam_id, name, pos, look, unit_spot, map_xy, layer="floor", audio_only=False):
    return {"cam_id": cam_id, "name": name, "layer": layer, "pos": pos, "look": look,
            "unit_spot": unit_spot, "audio_only": audio_only, "map_xy": map_xy}


CAMERAS = {c["cam_id"]: c for c in (
    _cam("CAM_01", "LEFT HALL", [11.4, 1.45, -6.55], [4.5, -0.25, -4.4], [7.6, -0.82, -5.5], [0.35, 0.24]),
    _cam("CAM_02", "RIGHT HALL", [12.55, 1.45, 4.05], [4.5, -0.25, 2.5], [7.8, -0.82, 3.2], [0.35, 0.68]),
    _cam("CAM_03", "SHOW STAGE", [22.2, 1.45, 6.0], [19.5, 0.25, 10.5], [19.5, -0.51, 10.5], [0.66, 0.88]),
    _cam("CAM_04", "KITCHEN", [24.5, 1.35, 9.2], [16.5, -0.1, 5.5], [22.5, -0.82, 7.0], [0.86, 0.82],
         audio_only=True),
    _cam("CAM_05", "MAIN HALL", [25.5, 1.45, -10.5], [16.5, -0.1, -6.0], [19.5, -0.82, -7.2], [0.74, 0.22]),
    _cam("CAM_06", "BACKROOM", [4.6, 1.45, 10.5], [3.3, -0.1, 7.8], [3.3, -0.82, 8.1], [0.16, 0.88]),
    _cam("CAM_07", "PRIZE CORNER", [11.2, 1.45, 10.2], [7.2, -0.2, 6.2], [8.8, -0.82, 7.8], [0.40, 0.88]),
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
    "LEFT_DOOR": [5.0, -0.82, -4.75],
    "RIGHT_DOOR": [5.0, -0.82, 2.65],
    "FRONT_VENT": [7.25, 1.45, -1.61],
    "SIDE_VENT": [3.53, -0.79, 2.45],
}


def _pos_of(u, loc):
    if loc == u["route"][0] and u.get("home_pos"):
        return list(u["home_pos"])
    if loc in CAMERAS:
        return list(CAMERAS[loc]["unit_spot"])
    return list(DOOR_SPOTS.get(loc, [0.0, -0.82, 0.0]))


def _is_vent(loc):
    return loc.startswith("VENT_") or loc in ("FRONT_VENT", "SIDE_VENT")


def _make_unit(uid, name, asset_key, role, home_pos, dwell_ticks, routes, phase="observing", wake_tick=None,
               walk_ticks=2):
    route, door = routes[0]
    return {"unit_id": uid, "name": name, "asset_key": asset_key, "role": role, "home_pos": home_pos,
            "routes": routes, "route_pick": 0, "route": list(route), "door": door, "route_idx": 0,
            "phase": phase, "dwell_ticks": dwell_ticks, "observe_left": dwell_ticks, "walk_ticks": walk_ticks,
            "walk_left": 0, "walk_progress": 0.0, "from_loc": route[0], "to_loc": route[0],
            "wake_tick": wake_tick, "ticks_at_door": 0, "base_cadence": dwell_ticks, "pressure": 0.0}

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
    def __init__(self, audio_dir, log_dir=None):
        self.audio_dir = Path(audio_dir)
        self._log_dir = log_dir
        self.classifier = AudioThreatClassifier(audio_dir)
        self.reset()

    def reset(self, shift_id: str = ""):
        self.shift_id = shift_id
        self.power_pct = self.min_power_pct = 100.0
        self.power_outage = False
        self.left_door_closed = self.right_door_closed = self.vent_door_closed = False
        self.active_view, self.active_cam = "office", "CAM_01"
        self.noise_aggression, self.emotion_modifier, self.emotion_label = 0.0, 1.0, "neutral"
        self.breached, self.breach_unit = False, None
        self.door_blocks = self.audio_scans = self.mic_alerts = self._scan_cursor = 0
        self.last_scan = self.last_mic = None
        self.units = {u["unit_id"]: u for u in (
            _make_unit("UNIT-01", "Freddy Fazbear", "unit1", "floor", [18.9, -0.51, 10.5], 3.0, [
                (["CAM_03", "CAM_08", "CAM_05", "CAM_02", "RIGHT_DOOR"], "right"),
            ]),
            _make_unit("UNIT-02", "Bonnie", "unit2", "floor", [20.2, -0.51, 10.5], 2.5, [
                (["CAM_03", "CAM_05", "CAM_01", "LEFT_DOOR"], "left"),
            ]),
            _make_unit("UNIT-03", "Lefty", "unit3", "hybrid", [2.4, -0.82, 8.4], 3.0, [
                (["CAM_06", "CAM_07", "CAM_02", "RIGHT_DOOR"], "right"),
                (["CAM_06", "VENT_05", "SIDE_VENT"], "vent"),
                (["CAM_06", "VENT_03", "VENT_02", "VENT_01", "FRONT_VENT"], "vent"),
            ], phase="deactivated", wake_tick=5),
            _make_unit("UNIT-04", "Mangle", "unit4", "vent_only", [4.1, -0.82, 7.8], 2.5, [
                (["CAM_06", "VENT_03", "VENT_04", "VENT_02", "VENT_01", "FRONT_VENT"], "vent"),
                (["CAM_06", "VENT_05", "SIDE_VENT"], "vent"),
            ]),
        )}

    @staticmethod
    def _location(u) -> str:
        return u["route"][u["route_idx"]]

    def power_drain_per_tick(self) -> float:
        return (0.8 + (1.4 if self.left_door_closed else 0.0) + (1.4 if self.right_door_closed else 0.0)
                + (1.4 if self.vent_door_closed else 0.0) + (0.4 if self.active_view == "cctv" else 0.0))

    def step(self, tick: int, clock: str) -> list[tuple]:
        events = []

        def emit(action, uid, loc, closed):
            self._log_incident(tick, clock, action, uid, loc, door_closed=closed)
            events.append((action, uid, loc))

        self.power_pct = min(100.0, max(0.0, self.power_pct - self.power_drain_per_tick()))
        self.min_power_pct = min(self.min_power_pct, self.power_pct)
        if self.power_pct <= 0.0:
            self.power_outage = True
            self.left_door_closed = self.right_door_closed = self.vent_door_closed = False

        for uid, u in self.units.items():
            loc = self._location(u)
            phase = u["phase"]
            if phase == "deactivated":
                if (u["wake_tick"] is not None and tick >= u["wake_tick"]) or self.noise_aggression >= 0.8:
                    u["phase"] = "activating"
                    emit("unit_activate", uid, loc, "")
                continue
            if phase == "activating":
                u["phase"] = "observing"
                u["observe_left"] = 1.5
                continue
            if phase == "at_door" or u["route_idx"] == len(u["route"]) - 1:
                closed = getattr(self, f"{u['door']}_door_closed")
                if closed and not self.power_outage:
                    u["route_pick"] = (u["route_pick"] + 1) % len(u["routes"])
                    nxt_route, nxt_door = u["routes"][u["route_pick"]]
                    u["route"], u["door"] = list(nxt_route), nxt_door
                    retreat_idx = 1 if len(u["route"]) > 2 else 0
                    u.update(route_idx=retreat_idx, phase="observing", observe_left=u["dwell_ticks"],
                             walk_left=0, walk_progress=0.0, from_loc=u["route"][retreat_idx],
                             to_loc=u["route"][retreat_idx], ticks_at_door=0, pressure=0.0)
                    self.door_blocks += 1
                    emit("door_block", uid, loc, closed)
                elif u["ticks_at_door"] >= 1:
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
                    u["from_loc"] = arrived
                    u["to_loc"] = arrived
                    u["walk_left"] = 0
                    u["walk_progress"] = 0.0
                    u["phase"] = "at_door" if u["route_idx"] == len(u["route"]) - 1 else "observing"
                    u["observe_left"] = u["dwell_ticks"]
                    emit("unit_advance", uid, arrived, "")
                else:
                    u["walk_progress"] = round(1.0 - (u["walk_left"] / max(1, u["walk_ticks"])), 3)
            elif phase == "observing":
                u["observe_left"] -= (1.0 + 0.5 * self.noise_aggression) * self.emotion_modifier
                if u["observe_left"] <= 0.0 and u["route_idx"] < len(u["route"]) - 1:
                    if u["route_idx"] == 0 and len(u["routes"]) > 1:
                        pick = (tick + u["route_pick"]) % len(u["routes"])
                        u["route_pick"] = pick
                        u["route"], u["door"] = list(u["routes"][pick][0]), u["routes"][pick][1]
                    cur = self._location(u)
                    nxt = u["route"][u["route_idx"] + 1]
                    u.update(phase="walking", from_loc=cur, to_loc=nxt, walk_left=u["walk_ticks"],
                             walk_progress=0.0, observe_left=u["dwell_ticks"])
                    emit("unit_walk", uid, nxt, "")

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
                   if self._location(u) == cam_id
                   or (u["phase"] == "walking" and u["to_loc"] == cam_id)
                   or (adj_door and self._location(u) == adj_door)]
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
        if u["phase"] == "deactivated":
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
                "last_scan", "last_mic")
        units = {}
        for uid, u in self.units.items():
            loc = self._location(u)
            walking = u["phase"] == "walking"
            if walking:
                a, b = _pos_of(u, u["from_loc"]), _pos_of(u, u["to_loc"])
                t = u["walk_progress"]
                world_pos = [round(a[i] + (b[i] - a[i]) * t, 3) for i in range(3)]
            else:
                world_pos = _pos_of(u, loc)
            units[uid] = {**{k: v for k, v in u.items() if k != "routes"}, "route": list(u["route"]),
                          "location": loc, "at_door": u["route_idx"] == len(u["route"]) - 1,
                          "world_pos": world_pos, "target_pos": _pos_of(u, u["to_loc"]),
                          "in_vent": _is_vent(loc) or (walking and _is_vent(u["to_loc"]))}
        return {**{k: getattr(self, k) for k in keys},
                "power_pct": round(self.power_pct, 2), "min_power_pct": round(self.min_power_pct, 2),
                "noise_aggression": round(self.noise_aggression, 2),
                "power_drain_per_tick": round(self.power_drain_per_tick(), 2), "cameras": CAMERAS, "units": units,
                "audio_model_winner": self.classifier.schema["winner"], "clip_count": len(self.classifier.clips)}
