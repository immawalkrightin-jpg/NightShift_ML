"""Turbine ventilation subsystem: replayed C-MAPSS engines, airflow/oxygen physics, SHAP scoring."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cmapss_features import (ACTIVE_SENSORS, RUL_CAP, SUBSYSTEM_MAP, build_cmapss_features, turbine_reasons)

TURB_BLUEPRINT = {
    "model": "turbine_dynamo.glb",
    "subsystems": list(SUBSYSTEM_MAP.keys()) + ["air_overdrive"],
    "description": "Industrial ventilation turbine feeding the underground shift rooms.",
}
TURB_SPECS = {
    "intake": "Intake: low-pressure compressor and fan section. Sensors: T24, Nf, NRf, BPR. Draws fresh air into the bypass duct.",
    "core": "Core: high-pressure compressor and combustor stage. Sensors: T30, P30, Nc, Ps30, NRc, phi. Sets overall thrust and airflow.",
    "exhaust": "Exhaust: low-pressure turbine and nozzle. Sensors: T50, htBleed. Expels hot gas; most sensitive to thermal wear.",
    "cooling_pipes": "Cooling pipes: HPT/LPT coolant bleed lines. Sensors: W31, W32. Keep turbine blades below thermal limits.",
    "air_overdrive": "Air overdrive: a surviving turbine carries the rerouted load at 2.0x duty, cycling 4 wear cycles per tick.",
}
TURB_FAILURE_DOC = {
    "intake": "Fan fouling or blade erosion lowers inlet mass flow and bypass ratio. Action: overhaul intake stage.",
    "core": "Compressor degradation raises outlet temperature and pressure drift. Action: overhaul compressor core.",
    "exhaust": "Turbine wear drives up exhaust temperature and bleed enthalpy. Action: overhaul turbine section.",
    "cooling_pipes": "Coolant bleed loss overheats turbine blades. Action: replace coolant lines.",
    "air_overdrive": "Sustained 2.0x load stalls the turbine within 7 ticks. Action: end air reroute or throttle down.",
}
KEY_SENSORS = ["s2", "s3", "s4", "s11"]
STALL_COST = 5000.0


class TurbineSubsystem:
    def __init__(self, cmapss_dir):
        d = Path(cmapss_dir)
        self.model = joblib.load(d / "model.joblib")
        self.explainer = joblib.load(d / "explainer.joblib")
        self.schema = json.loads((d / "schema.json").read_text())
        self.pool = json.loads((d / "cmapss_replay_pool.json").read_text())["turbines"]
        self.feats = self.schema["features"]
        self.reset()

    def reset(self):
        self.oxygen_pct = 100.0
        self.min_oxygen_pct = 100.0
        self.oxygen_warning = False
        self.ventilation_pct = 100.0
        self.air_reroute_source = None
        self.prevented_stalls = 0
        self.stalls = 0
        self.actual_cost = 0.0
        self.baseline_cost = 0.0
        self.turbines = {}
        for ep in self.pool:
            hist = ep["history"]
            self.turbines[ep["turbine_id"]] = {
                "ep": ep, "turbine_id": ep["turbine_id"], "engine_id": ep["engine_id"], "air_line": ep["air_line"], "room": ep["room"],
                "buffer": copy.deepcopy(hist[: ep["start_offset"] + 1]), "cursor": ep["start_offset"] + 1, "status": "online",
                "load_multiplier": 1.0, "overdrive_ticks": 0, "overhaul_ticks_left": 0, "overhaul_started_stalled": False,
                "rul_before_overhaul": 0.0, "counterfactual_branched": False, "baseline_cursor": 25, "baseline_stalled": False,
                "baseline_stall_tick": None, "last_cycle": hist[ep["start_offset"]]["cycle"],
            }
        self._recompute_loads()
        for t in self.turbines.values():
            self._score_turbine(t)

    # ---------- scoring ----------
    def _score_turbine(self, t):
        df = pd.DataFrame(t["buffer"][-45:])
        df["engine_id"] = 1
        X = build_cmapss_features(df)[self.feats].tail(1)
        pred = float(np.clip(self.model.predict(X)[0], 0.0, RUL_CAP))
        sv = np.asarray(self.explainer.shap_values(X))
        row = sv[0] if sv.ndim == 2 else sv
        order = np.argsort(-np.abs(row))[:6]
        t["contributions"] = [{"feature": self.feats[i], "value": float(X.iloc[0, i]), "shap": float(row[i]),
                               "direction": "extends" if row[i] > 0 else "reduces"} for i in order]
        t["reasons"] = turbine_reasons(self.feats, row, top=3)
        raw = {}
        for sub, sens in SUBSYSTEM_MAP.items():
            raw[sub] = float(sum(max(0.0, -row[i]) for i, f in enumerate(self.feats) if f.split("_")[0] in sens))
        mx = max(raw.values()) or 1.0
        t["subsystem_scores"] = {k: v / mx for k, v in raw.items()}
        th = self.schema["thresholds"]
        if pred <= th["critical_rul"] or t["status"] == "stalled":
            tier = "critical"
        elif pred <= th["warn_rul"]:
            tier = "warning"
        else:
            tier = "good"
        t["predicted_rul"], t["tier"] = pred, tier
        if t["load_multiplier"] > 1.0 and tier != "good":
            t["failure_mode"], t["recommended_action"] = "air_overdrive", "end_air_reroute_or_throttle"
        elif tier != "good":
            t["failure_mode"], t["recommended_action"] = "rul_degradation", "overhaul"
        else:
            t["failure_mode"], t["recommended_action"] = "nominal", "none"
        t["primary_subsystem"] = max(t["subsystem_scores"], key=t["subsystem_scores"].get) if tier != "good" else None
        last, warns = t["buffer"][-1], []
        for s in ACTIVE_SENSORS:
            lo, hi = self.schema["ranges"][s]
            if last[s] < lo or last[s] > hi:
                warns.append(f"{self.schema['stats'][s]['label']} outside historical range")
        t["warnings"] = warns

    # ---------- physics ----------
    def _recompute_loads(self):
        vent = 0.0
        for t in self.turbines.values():
            t["load_multiplier"] = 1.0
            if t["status"] == "online":
                vent += 50.0
        if self.air_reroute_source in ("A", "B"):
            for t in self.turbines.values():
                if t["air_line"] != self.air_reroute_source and t["status"] == "online":
                    t["load_multiplier"] = 2.0
                    vent += 35.0
        self.ventilation_pct = min(100.0, vent)

    def _next_rows(self, t, n):
        rows = []
        for _ in range(n):
            if t["counterfactual_branched"]:
                base = t["ep"]["healthy_baseline"]
                r = dict(base[t["baseline_cursor"] % len(base)])
                t["baseline_cursor"] += 1
            else:
                hist = t["ep"]["history"]
                r = dict(hist[min(t["cursor"], len(hist) - 1)])
                t["cursor"] += 1
            t["last_cycle"] += 1
            r["cycle"] = t["last_cycle"]
            rows.append(r)
        return rows

    def step(self, tick, throttle_pct=100):
        events = []
        for t in self.turbines.values():
            ep = t["ep"]
            if tick >= ep["actual_stall_step"] and not t["baseline_stalled"]:
                t["baseline_stalled"], t["baseline_stall_tick"] = True, tick
                self.baseline_cost += STALL_COST
            if t["status"] == "overhauling":
                t["overhaul_ticks_left"] -= 1
                if t["overhaul_ticks_left"] <= 0:
                    before = t["rul_before_overhaul"]
                    t["status"], t["overdrive_ticks"], t["counterfactual_branched"] = "online", 0, True
                    base = copy.deepcopy(ep["healthy_baseline"][:25])
                    for i, r in enumerate(base):
                        r["cycle"] = i + 1
                    t["buffer"], t["baseline_cursor"], t["last_cycle"] = base, 25, 25
                    self._recompute_loads()
                    self._score_turbine(t)
                    if t["overhaul_started_stalled"]:
                        events.append(("emergency_overhaul_done", t["turbine_id"], before, t["predicted_rul"], 0.0))
                    else:
                        self.prevented_stalls += 1
                        events.append(("overhaul_done", t["turbine_id"], before, t["predicted_rul"], 0.0))
                continue
            if t["status"] != "online":
                continue
            over = t["load_multiplier"] == 2.0
            rows = self._next_rows(t, 4 if over else 2)
            if over:
                t["overdrive_ticks"] += 1
                k = t["overdrive_ticks"]
                for r in rows:
                    r["s3"] += 4.0 * k
                    r["s4"] += 6.0 * k
                    r["s11"] += 0.25 * k
            else:
                t["overdrive_ticks"] = 0
            t["buffer"] = (t["buffer"] + rows)[-60:]
            if over and t["overdrive_ticks"] >= 7:
                t["status"] = "stalled"
                self.stalls += 1
                self.actual_cost += STALL_COST
                events.append(("overdrive_stall", t["turbine_id"], t["predicted_rul"], 0.0, STALL_COST))
            elif tick >= ep["actual_stall_step"] and not t["counterfactual_branched"]:
                t["status"] = "stalled"
                self.stalls += 1
                self.actual_cost += STALL_COST
                events.append(("turbine_stall", t["turbine_id"], t["predicted_rul"], 0.0, STALL_COST))
        self._recompute_loads()
        demand = 100.0 * (0.5 + 0.5 * (throttle_pct / 100.0))
        delta = (self.ventilation_pct - demand) * 0.13
        if self.ventilation_pct >= demand:
            delta = max(delta, 0.0) + 4.5
        self.oxygen_pct = float(np.clip(self.oxygen_pct + delta, 0.0, 100.0))
        self.min_oxygen_pct = min(self.min_oxygen_pct, self.oxygen_pct)
        self.oxygen_warning = self.oxygen_pct <= 65.0
        for t in self.turbines.values():
            self._score_turbine(t)
        return events

    # ---------- actions ----------
    def start_overhaul(self, turbine_id):
        t = self.turbines.get(turbine_id)
        if t is None:
            raise ValueError(f"Unknown turbine {turbine_id}")
        if t["status"] == "overhauling":
            raise ValueError(f"{turbine_id} is already overhauling")
        stalled = t["status"] == "stalled"
        cost = 2000.0 if stalled else 600.0
        t["overhaul_started_stalled"] = stalled
        t["rul_before_overhaul"] = t["predicted_rul"]
        t["status"], t["overhaul_ticks_left"] = "overhauling", 7 if stalled else 5
        self.actual_cost += cost
        self._recompute_loads()
        for x in self.turbines.values():
            self._score_turbine(x)
        return ("overhaul_started", turbine_id, t["rul_before_overhaul"], t["rul_before_overhaul"], cost)

    def set_air_reroute(self, source_line):
        if source_line not in ("A", "B", None):
            raise ValueError("source_line must be 'A', 'B' or None")
        self.air_reroute_source = source_line
        self._recompute_loads()
        for t in self.turbines.values():
            self._score_turbine(t)

    def inject_fault(self, turbine_id):
        t = self.turbines.get(turbine_id)
        if t is None:
            raise ValueError(f"Unknown turbine {turbine_id}")
        hist = t["ep"]["history"]
        buf = copy.deepcopy(hist[-30:])
        for r in buf:
            r["s3"] += 8.0
            r["s4"] += 12.0
            r["s11"] += 0.5
        t["buffer"], t["cursor"], t["last_cycle"] = buf, len(hist), buf[-1]["cycle"]
        t["counterfactual_branched"] = False
        self._score_turbine(t)

    # ---------- state ----------
    def state(self):
        out = {}
        for tid, t in self.turbines.items():
            out[tid] = {
                "turbine_id": tid, "engine_id": t["engine_id"], "air_line": t["air_line"], "room": t["room"], "status": t["status"],
                "load_multiplier": t["load_multiplier"], "overdrive_ticks": t["overdrive_ticks"], "overhaul_ticks_left": t["overhaul_ticks_left"],
                "predicted_rul": round(t["predicted_rul"], 2), "rul_cap": RUL_CAP, "tier": t["tier"], "failure_mode": t["failure_mode"],
                "recommended_action": t["recommended_action"], "primary_subsystem": t["primary_subsystem"],
                "subsystem_scores": t["subsystem_scores"], "contributions": t["contributions"], "reasons": t["reasons"],
                "warnings": t["warnings"], "counterfactual_branched": t["counterfactual_branched"],
                "baseline_stalled": t["baseline_stalled"], "baseline_stall_tick": t["baseline_stall_tick"],
                "recent_cycles": [{k: r[k] for k in ["cycle"] + KEY_SENSORS} for r in t["buffer"][-24:]],
                "specs": TURB_SPECS, "failure_doc": TURB_FAILURE_DOC,
            }
        return {
            "oxygen_pct": round(self.oxygen_pct, 2), "min_oxygen_pct": round(self.min_oxygen_pct, 2), "oxygen_warning": self.oxygen_warning,
            "ventilation_pct": self.ventilation_pct, "air_reroute_source": self.air_reroute_source,
            "hypoxia_failed": self.oxygen_pct <= 20.0, "turbines": out, "blueprint": TURB_BLUEPRINT,
        }
