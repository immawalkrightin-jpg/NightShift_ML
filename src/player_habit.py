"""Strictly causal player habit extractor and online-adapting predictor for Bonnie's flanking."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HABIT_CLASSES = ["left_guarded", "left_exposed", "terminal_distracted"]
HABIT_FEATURES = [
    "tick_frac", "power_norm", "temp_norm", "o2_norm",
    "in_office", "in_cctv", "in_terminal",
    "left_door_closed", "right_door_closed", "vent_door_closed",
    "watching_left", "watching_right", "watching_vents",
    "n_flagged_pumps", "n_flagged_turbines",
    "bonnie_near", "freddy_near",
    "recent_terminal_rate", "recent_cctv_rate",
    "recent_left_door_rate", "recent_right_door_rate",
    "recent_left_cam_rate", "ticks_since_left_check",
]
LEFT_CAMS = ("CAM_01", "CAM_05")
RIGHT_CAMS = ("CAM_02", "CAM_04", "CAM_08")


def label_next_state(active_view: str, active_cam: str, left_door_closed: bool,
                     right_door_closed: bool) -> tuple[int, int]:
    w_left = active_view == "cctv" and active_cam in LEFT_CAMS
    w_right = active_view == "cctv" and active_cam in RIGHT_CAMS
    left_open = not bool(left_door_closed)
    right_open = not bool(right_door_closed)
    if active_view == "terminal" and left_open:
        y_left = 2
    elif left_open and not w_left:
        y_left = 1
    else:
        y_left = 0
    y_right = int(right_open and not w_right)
    return y_left, y_right


def choose_bonnie_strategy(probs: list[float] | np.ndarray, right_exposed_prob: float) -> str:
    p_guard, p_exp, p_term = float(probs[0]), float(probs[1]), float(probs[2])
    if p_term >= 0.45:
        return "ambush"
    if p_guard >= 0.65 and float(right_exposed_prob) >= 0.55:
        return "flank_right"
    if p_guard >= 0.72:
        return "stalk_hold"
    return "pressure_left"


class HabitTracker:
    def __init__(self, window: int = 6):
        self.window = window
        self.reset()

    def reset(self) -> None:
        self.hist_term: list[int] = []
        self.hist_cctv: list[int] = []
        self.hist_lc: list[int] = []
        self.hist_rc: list[int] = []
        self.hist_lcam: list[int] = []
        self.since_left = 0

    def _rate(self, hist: list[int]) -> float:
        tail = hist[-self.window:]
        return float(np.mean(tail)) if tail else 0.0

    def extract(self, snap: dict) -> np.ndarray:
        tick = float(snap.get("tick", 0) or 0)
        power = float(snap.get("power_pct", 100.0) or 0.0)
        temp = float(snap.get("room_temp_c", 22.0) or 0.0)
        o2 = float(snap.get("oxygen_pct", 100.0) or 0.0)
        view = str(snap.get("active_view", "office"))
        cam = str(snap.get("active_cam", ""))
        lc = bool(snap.get("left_door_closed", False))
        rc = bool(snap.get("right_door_closed", False))
        vc = bool(snap.get("vent_door_closed", False))
        n_pumps = float(snap.get("n_flagged_pumps", 0) or 0)
        n_turb = float(snap.get("n_flagged_turbines", 0) or 0)
        u1 = str(snap.get("unit1_loc", ""))
        u2 = str(snap.get("unit2_loc", ""))

        in_office = view == "office"
        in_cctv = view == "cctv"
        in_terminal = view == "terminal"
        w_left = in_cctv and cam in LEFT_CAMS
        w_right = in_cctv and cam in RIGHT_CAMS
        w_vent = in_cctv and cam.startswith("VENT_")
        bonnie_near = u2 in ("CAM_01", "LEFT_DOOR")
        freddy_near = u1 in ("CAM_02", "RIGHT_DOOR")

        self.since_left = 0 if (w_left or lc) else self.since_left + 1
        self.hist_term.append(int(in_terminal))
        self.hist_cctv.append(int(in_cctv))
        self.hist_lc.append(int(lc))
        self.hist_rc.append(int(rc))
        self.hist_lcam.append(int(w_left))

        return np.array([
            tick / 36.0, power / 100.0, (temp - 20.0) / 40.0, o2 / 100.0,
            float(in_office), float(in_cctv), float(in_terminal),
            float(lc), float(rc), float(vc),
            float(w_left), float(w_right), float(w_vent),
            n_pumps, n_turb,
            float(bonnie_near), float(freddy_near),
            self._rate(self.hist_term), self._rate(self.hist_cctv),
            self._rate(self.hist_lc), self._rate(self.hist_rc),
            self._rate(self.hist_lcam), min(self.since_left, 10) / 10.0,
        ], dtype=np.float32)


def _to_bool(col: pd.Series) -> pd.Series:
    return col.astype(str).str.lower().isin(["true", "1"])


def _count(val) -> int:
    if pd.isna(val):
        return 0
    return len([p for p in str(val).split(";") if p.strip()])


def build_dataset_from_csv(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    for c in ("left_door_closed", "right_door_closed", "vent_door_closed"):
        df[c] = _to_bool(df[c])
    df["n_flagged_pumps"] = df["flagged_pumps"].map(_count).astype(int)
    df["n_flagged_turbines"] = df["flagged_turbines"].map(_count).astype(int)

    xs, yl, yr, groups, meta = [], [], [], [], []
    for shift_id, g in df.groupby("shift_id", sort=False):
        snaps = g.groupby("tick", sort=True).last().reset_index()
        if len(snaps) < 4:
            continue
        tracker = HabitTracker()
        rows = snaps.to_dict("records")
        for i in range(len(rows) - 1):
            cur, nxt = rows[i], rows[i + 1]
            gap = nxt["tick"] - cur["tick"]
            if not (0 < gap <= 2):
                continue
            xs.append(tracker.extract(cur))
            a, b = label_next_state(nxt["active_view"], nxt["active_cam"],
                                    nxt["left_door_closed"], nxt["right_door_closed"])
            yl.append(a)
            yr.append(b)
            groups.append(str(shift_id))
            meta.append((str(shift_id), int(cur["tick"])))

    X = np.vstack(xs).astype(np.float32) if xs else np.zeros((0, len(HABIT_FEATURES)), dtype=np.float32)
    y_left = np.array(yl, dtype=np.int64)
    y_right = np.array(yr, dtype=np.int64)
    grp = np.array(groups, dtype=object)
    frame = pd.DataFrame(X, columns=HABIT_FEATURES)
    frame["shift_id"] = [m[0] for m in meta]
    frame["tick"] = [m[1] for m in meta]
    frame["y_left"] = y_left
    frame["y_right"] = y_right
    return X, y_left, y_right, grp, frame


class PlayerHabitPredictor:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.loaded = False
        self.schema: dict = {}
        self.metadata: dict = {}
        self.tracker = HabitTracker()
        self._base_scaler = None
        self._base_left = None
        self._base_right = None
        self.scaler = None
        self.left_clf = None
        self.right_clf = None
        self._prev_x = None
        self.online_updates = 0
        self.last_prediction = self._default_pred()

        left_p = self.model_dir / "habit_sgd.joblib"
        right_p = self.model_dir / "right_sgd.joblib"
        schema_p = self.model_dir / "schema.json"
        if left_p.exists() and right_p.exists() and schema_p.exists():
            left_bundle = joblib.load(left_p)
            right_bundle = joblib.load(right_p)
            self.schema = json.loads(schema_p.read_text(encoding="utf-8"))
            meta_p = self.model_dir / "metadata.json"
            if meta_p.exists():
                self.metadata = json.loads(meta_p.read_text(encoding="utf-8"))
            self._base_scaler = left_bundle["scaler"]
            self._base_left = left_bundle["clf"]
            self._base_right = right_bundle["clf"]
            self.loaded = True
            self.reset_shift()

    def _default_pred(self) -> dict:
        return {
            "loaded": self.loaded,
            "predicted_state": "left_guarded",
            "probs": {c: (1.0 if i == 0 else 0.0) for i, c in enumerate(HABIT_CLASSES)},
            "right_exposed_prob": 0.5,
            "bonnie_strategy": "pressure_left",
            "online_updates": self.online_updates,
            "latency_ms": 0.0,
        }

    def reset_shift(self) -> None:
        self.tracker.reset()
        self._prev_x = None
        self.online_updates = 0
        if self.loaded:
            self.scaler = copy.deepcopy(self._base_scaler)
            self.left_clf = copy.deepcopy(self._base_left)
            self.right_clf = copy.deepcopy(self._base_right)
            self.left_clf.learning_rate = "constant"
            self.left_clf.eta0 = 0.05
            self.right_clf.learning_rate = "constant"
            self.right_clf.eta0 = 0.05
        self.last_prediction = self._default_pred()

    def predict_from_features(self, x_vec: np.ndarray) -> dict:
        if not self.loaded:
            return self._default_pred()
        t0 = time.perf_counter()
        z = self.scaler.transform(np.asarray(x_vec, dtype=np.float64).reshape(1, -1))
        raw = self.left_clf.predict_proba(z)[0]
        probs = np.zeros(len(HABIT_CLASSES), dtype=np.float64)
        for cls, p in zip(self.left_clf.classes_, raw):
            probs[int(cls)] = p
        right_raw = self.right_clf.predict_proba(z)[0]
        right_p = 0.5
        for cls, p in zip(self.right_clf.classes_, right_raw):
            if int(cls) == 1:
                right_p = float(p)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "loaded": True,
            "predicted_state": HABIT_CLASSES[int(np.argmax(probs))],
            "probs": {c: float(probs[i]) for i, c in enumerate(HABIT_CLASSES)},
            "right_exposed_prob": right_p,
            "bonnie_strategy": choose_bonnie_strategy(probs, right_p),
            "online_updates": self.online_updates,
            "latency_ms": float(latency_ms),
        }

    def observe_and_predict(self, snap: dict, allow_online: bool = True) -> dict:
        x = self.tracker.extract(snap)
        y_left, y_right = label_next_state(
            str(snap.get("active_view", "office")), str(snap.get("active_cam", "")),
            bool(snap.get("left_door_closed", False)), bool(snap.get("right_door_closed", False)))
        if self.loaded and allow_online and self._prev_x is not None:
            prev_z = np.asarray(self.scaler.transform(np.asarray(self._prev_x, dtype=np.float64).reshape(1, -1)), dtype=np.float64)
            self.left_clf.partial_fit(prev_z, np.array([y_left], dtype=np.int64),
                                      classes=np.array([0, 1, 2], dtype=np.int64))
            self.right_clf.partial_fit(prev_z, np.array([y_right], dtype=np.int64),
                                       classes=np.array([0, 1], dtype=np.int64))
            self.online_updates += 1
        self._prev_x = x.copy()
        pred = self.predict_from_features(x)
        self.last_prediction = pred
        return pred
