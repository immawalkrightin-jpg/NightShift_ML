"""NightShift plant simulator: 36-tick night shift, 4 pumps, cooling / reroute / overdrive mechanics."""
import copy
import csv
import json
import os
import sys
import random
import threading
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore", message="LightGBM binary classifier")

import numpy as np
import pandas as pd

try:
    from features import SENSORS, ERRORS, COMPS, build_features
    from reason_codes import reasons as _reasons
    from turbine_sim import TurbineSubsystem
    from security_sim import SecuritySubsystem
except ImportError:  # package-style import
    from .features import SENSORS, ERRORS, COMPS, build_features
    from .reason_codes import reasons as _reasons
    from .turbine_sim import TurbineSubsystem
    from .security_sim import SecuritySubsystem

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
N_TICKS, FAIL_COST = 36, 4500.0

BLUEPRINT = {
    "comp1": {"name": "Terminal box (voltage)", "sensor": "volt", "linked": ["error1"], "service_life_days": 120},
    "comp2": {"name": "Motor and fan (rotation)", "sensor": "rotate", "linked": ["error2", "error3"], "service_life_days": 150},
    "comp3": {"name": "Pump casing (pressure)", "sensor": "pressure", "linked": ["error4"], "service_life_days": 180},
    "comp4": {"name": "Coupling (vibration)", "sensor": "vibration", "linked": ["error5"], "service_life_days": 200},
    "overdrive_pressure": {"name": "2.0x reroute overdrive", "sensor": "pressure", "linked": ["error4", "error5"], "service_life_days": None},
}
LINKED = {c: BLUEPRINT[c]["linked"] for c in BLUEPRINT if c.startswith("comp")}
SPECS = {
    "comp1": "Junction box feeding the motor; watch supply voltage swings and error1 trips.",
    "comp2": "Motor + cooling fan; rotation speed drift signals bearing or winding wear.",
    "comp3": "Pump housing and seals; pressure creep points to casing or seal fatigue.",
    "comp4": "Shaft coupling; rising vibration means misalignment or element wear.",
    "overdrive_pressure": "Backup-line pumps run at 2.0x load during a reroute; limited endurance.",
}
FAILURE_DOC = {
    "comp1": "Voltage instability, repeated error1, eventual motor trip.",
    "comp2": "Rotation loss, overheating, error2/error3 bursts, seizure.",
    "comp3": "Pressure excursion, leaks, error4 alarms, casing rupture.",
    "comp4": "Vibration spike, error5 alarms, coupling shear and shaft damage.",
    "overdrive_pressure": "Sustained 2.0x load raises pressure + vibration; breakdown after ~8 ticks.",
}
STRAIN = {"volt": 14.0, "rotate": -55.0, "pressure": 22.0, "vibration": 7.5}
SUMMARY_KEYS = ["prevented_failures", "breakdowns", "false_alarms", "wrong_part_swaps",
                "actual_cost", "baseline_cost", "net_saved", "max_temp_c",
                "prevented_stalls", "turbine_stalls", "min_oxygen_pct",
                "door_blocks", "min_power_pct"]


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return str(o)


class PlantSimulator:
    def __init__(self, model, pipe, explainer, parts, schema, thresholds, pool_path, log_dir=None, cmapss_dir=None,
                 audio_dir=None):
        self.model, self.pipe, self.explainer, self.parts = model, pipe, explainer, parts
        self.schema, self.thresholds, self.log_dir = schema, thresholds, log_dir
        self._lock = threading.RLock()
        with open(pool_path, "r", encoding="utf-8") as fh:
            self._episodes = json.load(fh)["episodes"]
        cdir = Path(cmapss_dir) if cmapss_dir else (ROOT / "models" / "cmapss")
        self.turbines = TurbineSubsystem(cdir) if (cdir / "cmapss_replay_pool.json").exists() else None
        adir = Path(audio_dir) if audio_dir else (ROOT / "models" / "audio")
        self.security = (SecuritySubsystem(adir, log_dir=log_dir)
                         if (adir / "audio_replay_pool.json").exists() else None)
        self.reset()

    # ------------------------------------------------------------------ logging
    def _dir(self):
        d = Path(os.environ.get("LOG_DIR") or self.log_dir or (ROOT / "data" / "logs"))
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        return d

    def _append(self, name, header, row=None, text=None):
        try:
            d = self._dir()
            if d is None:
                return
            f = d / name
            new = not f.exists()
            with open(f, "a", newline="", encoding="utf-8") as fh:
                if text is not None:
                    fh.write(text + "\n")
                    return
                w = csv.writer(fh)
                if new:
                    w.writerow(header)
                w.writerow(row)
        except OSError:
            pass

    def _log_event(self, action, pump_id="", comp="", risk_before="", risk_after="", cost_delta=0.0):
        p = self.pumps.get(pump_id)
        mult = p["load_multiplier"] if p else (2.0 if self.reroute_source_line else 1.0)
        bft = p["actual_failure_step"] if p else ""
        self.event_log.append({"tick": self.tick, "clock": self.clock, "action": action,
                               "pump_id": pump_id, "comp": comp, "cost_delta": cost_delta})
        self.event_log = self.event_log[-40:]
        self._append("maintenance_events.csv",
                     ["timestamp_utc", "shift_id", "tick", "pump_id", "action", "target_comp", "risk_before",
                      "risk_after", "backup_load_mult", "cost_delta", "baseline_failure_tick", "net_saved"],
                     [datetime.now(timezone.utc).isoformat(), self.shift_id, self.tick, pump_id, action, comp,
                      risk_before, risk_after, mult, cost_delta, bft, self.totals["net_saved"]])

    def _write_telemetry(self):
        ps = list(self.pumps.values())
        cnt = lambda s: sum(1 for p in ps if p["status"] == s)
        self._append("shift_telemetry.csv",
                     ["timestamp_utc", "shift_id", "tick", "clock", "room_temp_c", "cooling_pct", "throttle_pct",
                      "production_score", "pumps_online", "pumps_replacing", "pumps_failed", "reroute_source_line",
                       "oxygen_pct", "turbines_online", "power_pct"],
                     [datetime.now(timezone.utc).isoformat(), self.shift_id, self.tick, self.clock,
                      round(self.room_temp_c, 2), self.cooling_pct, self.throttle_pct, round(self.production_score, 2),
                      cnt("online"), cnt("replacing"), cnt("failed"), self.reroute_source_line or "",
                       round(self.turbines.oxygen_pct, 2) if self.turbines else 100.0,
                       sum(1 for t in self.turbines.turbines.values() if t["status"] == "online") if self.turbines else 0,
                       round(self.security.power_pct, 2) if self.security else 100.0])

    def _log_player(self, action: str):
        if self.security is None:
            return
        fp = [pid for pid, p in self.pumps.items() if p.get("tier") not in (None, "good")]
        ft = ([tid for tid, t in self.turbines.turbines.items() if t.get("tier") not in (None, "good")]
              if self.turbines else [])
        self.security.log_player_snapshot(
            self.tick, self.clock, round(self.room_temp_c, 2),
            round(self.turbines.oxygen_pct, 2) if self.turbines else 100.0, fp, ft, action)

    def _write_summary(self):
        if self._summary_written:
            return
        self._summary_written = True
        rec = {"shift_id": self.shift_id, "status": self.status, "cause": self.cause, "final_tick": self.tick,
               "max_temp_c": self.totals["max_temp_c"], "production_score": round(self.production_score, 2)}
        rec.update({k: self.totals[k] for k in SUMMARY_KEYS if k != "max_temp_c"})
        self._append("shift_summaries.jsonl", None, text=json.dumps(rec, default=_default))

    # ------------------------------------------------------------------ scoring
    def _score_pump(self, p):
        tel = pd.DataFrame(p["buffer"])
        tel["datetime"] = pd.to_datetime(tel["datetime"]).astype("datetime64[ns]")
        tel["machineID"] = 1
        tel = tel[["datetime", "machineID"] + SENSORS]
        last = tel["datetime"].iloc[-1]
        rows = [(last, 1, e) for e in ERRORS for _ in range(int(p["errors_last_24h"].get(e, 0)))]
        rows.append((last, 0, "error1"))
        errors = pd.DataFrame(rows, columns=["datetime", "machineID", "errorID"])
        errors["datetime"] = errors["datetime"].astype("datetime64[ns]")
        maint = pd.DataFrame([(last - pd.Timedelta(days=float(p["days_since"][c])), 1, c) for c in COMPS],
                             columns=["datetime", "machineID", "comp"])
        maint["datetime"] = maint["datetime"].astype("datetime64[ns]")
        machines = pd.DataFrame([{"machineID": 1, "model": p["model"], "age": p["age"]}])
        feats = build_features(dict(telemetry=tel, errors=errors, maint=maint, machines=machines))
        fl = list(self.schema["features"])
        X = feats[fl].tail(1)
        prob = float(self.model.predict_proba(X)[0, 1])
        Z = self.pipe.named_steps["prep"].transform(X)
        sv = self.explainer.shap_values(Z)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        row = sv[0]
        z_cols = list(Z.columns)
        top = sorted(zip(z_cols, row), key=lambda kv: -abs(kv[1]))[:6]
        p["contributions"] = [{"feature": f, "value": float(Z[f].iloc[0]), "shap": float(v),
                               "direction": "raises" if v > 0 else "lowers"} for f, v in top]
        p["reasons"] = [str(r) for r in _reasons(z_cols, row, top=3)]
        p["component_scores"] = {c: float(m.predict_proba(X)[0, 1]) for c, m in self.parts.items()}
        p["failure_probability_24h"] = prob
        warns, latest, ranges = [], p["buffer"][-1], self.schema.get("ranges", {}) or {}
        for s in SENSORS:
            r = ranges.get(s)
            lo, hi = (r.get("min"), r.get("max")) if isinstance(r, dict) else (r if r else (None, None))
            v = float(latest[s])
            if hi is not None and v > hi:
                warns.append(f"{s} high ({v:.1f} > {hi:.1f})")
            if lo is not None and v < lo:
                warns.append(f"{s} low ({v:.1f} < {lo:.1f})")
        p["warnings"] = warns
        p["tier"] = ("critical" if prob >= self.thresholds["critical"]
                     else "warning" if prob >= self.thresholds["warn"] else "good")
        p["recommended_comp"] = None
        if p["load_multiplier"] > 1.0 and p["tier"] != "good":
            p["failure_mode"], p["recommended_action"] = "overdrive_pressure", "reroute_or_throttle"
        elif p["tier"] != "good":
            p["failure_mode"], p["recommended_action"] = "component_wear", "replace"
            p["recommended_comp"] = max(p["component_scores"], key=p["component_scores"].get)
        else:
            p["failure_mode"], p["recommended_action"] = "nominal", "none"

    def _score_all(self):
        for p in self.pumps.values():
            self._score_pump(p)

    # ------------------------------------------------------------------ mechanics
    def _append_reading(self, p, src, add_strain=False):
        next_dt = pd.Timestamp(p["buffer"][-1]["datetime"]) + pd.Timedelta(hours=1)
        new = {"datetime": next_dt.isoformat(), **{s: float(src[s]) for s in SENSORS}}
        if add_strain:
            for s, d in STRAIN.items():
                new[s] = max(0.0, new[s] + d)
        p["buffer"].pop(0)
        p["buffer"].append(new)
        for c in COMPS:
            p["days_since"][c] = float(p["days_since"][c]) + 1.0 / 24.0
        if p["counterfactual_branched"] and p["overdrive_ticks"] < 4:
            p["errors_last_24h"] = {e: 0 for e in ERRORS}
        else:
            p["errors_last_24h"] = dict(src["errors_24h"])

    def _recompute_loads(self):
        online = [p for p in self.pumps.values() if p["status"] == "online"]
        for p in self.pumps.values():
            p["load_multiplier"] = 1.0
        backup_has = False
        if self.reroute_source_line in ("A", "B"):
            backup = "B" if self.reroute_source_line == "A" else "A"
            for p in online:
                if str(p["line"]) == backup:
                    p["load_multiplier"], backup_has = 2.0, True
        self.cooling_pct = min(100.0, len(online) * 25.0 + (30.0 if backup_has else 0.0))

    def _update_net(self):
        t, ts = self.totals, self.turbines
        t["actual_cost"] = round(self._pump_actual_cost + (ts.actual_cost if ts else 0.0), 2)
        t["baseline_cost"] = round(self._pump_baseline_cost + (ts.baseline_cost if ts else 0.0), 2)
        t["net_saved"] = round(t["baseline_cost"] - t["actual_cost"], 2)
        t["prevented_stalls"] = ts.prevented_stalls if ts else 0
        t["turbine_stalls"] = ts.stalls if ts else 0
        t["min_oxygen_pct"] = round(ts.min_oxygen_pct, 2) if ts else 100.0

    def _breakdown(self, p, action, overdrive=False):
        p["status"], p["replace_comp"], p["replace_ticks_left"] = "failed", None, 0
        p["overdrive_failed"] = overdrive or p["overdrive_failed"]
        self.totals["breakdowns"] += 1
        self._pump_actual_cost += FAIL_COST
        self._update_net()
        self._log_event(action, p["pump_id"], "", p["failure_probability_24h"], "", FAIL_COST)

    def _advance(self, p):
        tl = p["timeline"]
        if p["counterfactual_branched"]:
            hb = p["healthy_baseline"]
            src = hb[p["baseline_cursor"] % len(hb)]
            p["baseline_cursor"] += 1
        else:
            src = tl[min(23 + self.tick, len(tl) - 1)]
        strain = p["status"] == "online" and p["load_multiplier"] == 2.0
        if strain:
            p["overdrive_ticks"] += 1
        elif p["load_multiplier"] == 1.0:
            p["overdrive_ticks"] = 0
        self._append_reading(p, src, add_strain=strain)
        if strain:
            if p["overdrive_ticks"] >= 4:
                for e in ("error4", "error5"):
                    p["errors_last_24h"][e] = max(1, int(p["errors_last_24h"].get(e, 0)))
            if p["overdrive_ticks"] >= 8:
                self._breakdown(p, "overdrive_breakdown", overdrive=True)
        if self.tick >= p["actual_failure_step"]:
            if not p["counterfactual_branched"] and p["status"] == "online":
                self._breakdown(p, "breakdown")
            if not p["baseline_failed"]:
                p["baseline_failed"] = True
                self._pump_baseline_cost += FAIL_COST

    def _splice_healthy(self, p):
        last_dt = pd.Timestamp(p["buffer"][-1]["datetime"])
        hb = copy.deepcopy(p["healthy_baseline"][0:24])
        p["buffer"] = [{"datetime": (last_dt - pd.Timedelta(hours=23 - i)).isoformat(),
                        **{s: float(r[s]) for s in SENSORS}} for i, r in enumerate(hb)]
        p["errors_last_24h"] = {e: 0 for e in ERRORS}
        p["baseline_cursor"], p["counterfactual_branched"] = 24, True

    def _finish_replace(self, p):
        comp, started_failed = p["replace_comp"], p["replace_started_failed"]
        p["status"], p["replace_comp"], p["replace_ticks_left"] = "online", None, 0
        p["days_since"][comp] = 0.0
        for e in LINKED.get(comp, []):
            p["errors_last_24h"][e] = 0
        hit = comp == p["actual_failure_comp"]
        action = None
        if started_failed and (hit or p["overdrive_failed"]):
            self._splice_healthy(p)
            p["overdrive_ticks"], p["overdrive_failed"] = 0, False
            action = "emergency_repair_done"
        elif not started_failed and hit and not p["counterfactual_branched"]:
            self._splice_healthy(p)
            self.totals["prevented_failures"] += 1
            action = "replace_done"
        else:
            action = "unnecessary_swap"
            if not hit and not p["counterfactual_branched"]:
                self.totals["wrong_part_swaps"] += 1
                action = "wrong_part"
            if p["risk_before_replace"] < self.thresholds["warn"] and (p["actual_failure_step"] - self.tick) > 24:
                self.totals["false_alarms"] += 1
        self._update_net()
        self._score_pump(p)
        self._log_event(action, p["pump_id"], comp, p["risk_before_replace"], p["failure_probability_24h"], 0.0)

    def _heat(self):
        net = 3.8 * (self.throttle_pct / 100.0) - 4.0 * (self.cooling_pct / 100.0)
        if net > 0:
            self.room_temp_c += net
        else:
            self.room_temp_c = max(20.0, self.room_temp_c + net - 0.15 * max(0.0, self.room_temp_c - 22.0))
        self.totals["max_temp_c"] = round(max(self.totals["max_temp_c"], self.room_temp_c), 2)
        self.thermal_warning = self.room_temp_c >= 45.0
        self.production_score += round(self.throttle_pct * (self.cooling_pct / 100.0) * 0.1, 2)

    # ------------------------------------------------------------------ public API
    def reset(self, night=None):
        with self._lock:
            chosen = sorted(self._episodes, key=lambda e: e["pump_id"])[:4]
            self.shift_id, self.tick, self.clock = uuid.uuid4().hex[:8], 0, "00:00"
            self.status, self.cause, self.frozen = "running", "", False
            self.room_temp_c, self.thermal_warning, self.throttle_pct = 22.0, False, 100
            self.cooling_pct, self.production_score, self.reroute_source_line = 100.0, 0.0, None
            self.event_log, self._summary_written = [], False
            self.totals = {"prevented_failures": 0, "breakdowns": 0, "false_alarms": 0, "wrong_part_swaps": 0,
                           "actual_cost": 0.0, "baseline_cost": 0.0, "net_saved": 0.0, "max_temp_c": 22.0,
                           "prevented_stalls": 0, "turbine_stalls": 0, "min_oxygen_pct": 100.0,
                           "door_blocks": 0, "min_power_pct": 100.0}
            self._pump_actual_cost, self._pump_baseline_cost = 0.0, 0.0
            if self.turbines:
                self.turbines.reset()
            if self.security:
                use_night = self.security.night if night is None else int(night)
                self.security.reset(self.shift_id, night=use_night)
            self.pumps = {}
            for ep in chosen:
                tl = ep["timeline"]
                self.pumps[ep["pump_id"]] = {
                    "pump_id": ep["pump_id"], "line": ep["line"], "machine_id": ep["machine_id"],
                    "model": ep["model"], "age": ep["age"], "actual_failure_comp": ep["actual_failure_comp"],
                    "actual_failure_step": ep["actual_failure_step"], "timeline": tl,
                    "healthy_baseline": ep["healthy_baseline"],
                    "buffer": copy.deepcopy(tl[0:24]),
                    "errors_last_24h": dict(tl[23]["errors_24h"]), "days_since": dict(tl[23]["days_since"]),
                    "status": "online", "load_multiplier": 1.0, "overdrive_ticks": 0, "overdrive_failed": False,
                    "replace_comp": None, "replace_ticks_left": 0, "replace_started_failed": False,
                    "risk_before_replace": 0.0, "counterfactual_branched": False,
                    "baseline_cursor": 24, "baseline_failed": False,
                }
            self._recompute_loads()
            self._score_all()
            self._update_net()
            return self.state()

    def step(self, force=False):
        with self._lock:
            if self.status != "running" or (self.frozen and not force):
                return self.state()
            self.tick += 1
            self.clock = f"{(self.tick * 10) // 60:02d}:{(self.tick * 10) % 60:02d}"
            for p in self.pumps.values():
                if p["status"] == "replacing":
                    p["replace_ticks_left"] -= 1
                    if p["replace_ticks_left"] <= 0:
                        self._finish_replace(p)
            self._recompute_loads()
            for p in self.pumps.values():
                self._advance(p)
            self._recompute_loads()
            self._heat()
            if self.turbines:
                for action, tid, before, after, cost in self.turbines.step(self.tick, self.throttle_pct):
                    self._log_event(action, tid, "", before, after, cost)
            if self.security:
                if hasattr(self.security, "update_habit_context"):
                    n_fp = sum(1 for p in self.pumps.values() if p.get("tier") not in (None, "good"))
                    n_ft = sum(1 for t in (self.turbines.turbines.values() if self.turbines else ())
                               if t.get("tier") not in (None, "good"))
                    o2_pct = self.turbines.oxygen_pct if self.turbines else 100.0
                    self.security.update_habit_context(self.room_temp_c, o2_pct, n_fp, n_ft)
                for action, uid, detail in self.security.step(self.tick, self.clock):
                    self._log_event(action, uid, detail)
                if getattr(self.security, "chica_kitchen_heat", False):
                    self.room_temp_c += 1.0
                    self.totals["max_temp_c"] = round(max(self.totals["max_temp_c"], self.room_temp_c), 2)
                    self.thermal_warning = self.room_temp_c >= 45.0
                self.totals["door_blocks"] = self.security.door_blocks
                self.totals["min_power_pct"] = round(self.security.min_power_pct, 2)
            self._update_net()
            if self.room_temp_c >= 60.0:
                self.status, self.cause = "failed", "thermal_overload"
            elif self.turbines and self.turbines.oxygen_pct <= 20.0:
                self.status, self.cause = "failed", "hypoxia_blackout"
            elif self.security and self.security.breached:
                self.status, self.cause = "failed", "security_breach"
            elif self.tick >= N_TICKS:
                self.status, self.cause = "survived", "made_it_to_6am"
            self._score_all()
            self._write_telemetry()
            self._log_player("tick")
            if self.status != "running":
                self._write_summary()
            return self.state()

    def _pump(self, pump_id):
        if pump_id not in self.pumps:
            raise ValueError(f"unknown pump_id: {pump_id}")
        return self.pumps[pump_id]

    def start_replace(self, pump_id, comp):
        with self._lock:
            p = self._pump(pump_id)
            if comp not in COMPS:
                raise ValueError(f"unknown component: {comp}")
            if p["status"] == "replacing":
                raise ValueError("pump is already being replaced")
            if self.status != "running":
                raise ValueError("shift is not running")
            p["replace_started_failed"] = p["status"] == "failed"
            p["risk_before_replace"] = p["failure_probability_24h"]
            p["status"], p["replace_comp"] = "replacing", comp
            p["replace_ticks_left"] = 6 if p["replace_started_failed"] else 4
            cost = 1500.0 if p["replace_started_failed"] else 400.0
            self._pump_actual_cost += cost
            self._recompute_loads()
            self._update_net()
            self._log_event("replace_start", pump_id, comp, p["risk_before_replace"], "", cost)
            self._log_player(f"replace_{comp}")
            return self.state()

    def set_throttle(self, pct):
        with self._lock:
            if int(pct) not in (100, 60, 25):
                raise ValueError("throttle must be 100, 60 or 25")
            self.throttle_pct = int(pct)
            self._log_player(f"throttle_{self.throttle_pct}")
            return self.state()

    def set_reroute(self, source_line):
        with self._lock:
            if source_line not in ("A", "B", None):
                raise ValueError("source_line must be 'A', 'B' or None")
            self.reroute_source_line = source_line
            self._recompute_loads()
            self._score_all()
            self._log_event("reroute_on" if source_line else "reroute_off")
            self._log_player("reroute")
            return self.state()

    def start_turbine_overhaul(self, turbine_id):
        with self._lock:
            if self.turbines is None:
                raise ValueError("turbine subsystem unavailable")
            if self.status != "running":
                raise ValueError("shift is not running")
            action, tid, before, after, cost = self.turbines.start_overhaul(turbine_id)
            self._update_net()
            self._log_event(action, tid, "", before, after, cost)
            self._log_player("overhaul")
            return self.state()

    def set_air_reroute(self, source_line):
        with self._lock:
            if self.turbines is None:
                raise ValueError("turbine subsystem unavailable")
            self.turbines.set_air_reroute(source_line)
            self._log_event("air_reroute_on" if source_line else "air_reroute_off")
            self._log_player("air_reroute")
            return self.state()

    def inject_turbine_fault(self, turbine_id):
        with self._lock:
            if self.turbines is None:
                raise ValueError("turbine subsystem unavailable")
            self.turbines.inject_fault(turbine_id)
            self._log_event("inject_turbine_fault", turbine_id)
            return self.state()

    def set_freeze(self, flag):
        with self._lock:
            self.frozen = bool(flag)
            return self.state()

    def inject_fault(self, pump_id, comp):
        with self._lock:
            p = self._pump(pump_id)
            if comp not in COMPS:
                raise ValueError(f"unknown component: {comp}")
            sensor = BLUEPRINT[comp]["sensor"]
            for row in p["buffer"][-6:]:
                row[sensor] = max(0.0, row[sensor] + STRAIN[sensor])
            for e in LINKED[comp]:
                p["errors_last_24h"][e] = max(1, int(p["errors_last_24h"].get(e, 0)))
            before = p["failure_probability_24h"]
            self._score_pump(p)
            self._log_event("inject_fault", pump_id, comp, before, p["failure_probability_24h"], 0.0)
            return self.state()

    # ------------------------------------------------------------------ security
    def _require_security(self):
        if self.security is None:
            raise ValueError("security subsystem unavailable")
        return self.security

    def set_door(self, side, closed):
        with self._lock:
            self._require_security().set_door(side, closed)
            self._log_player(f"door_{side}_{'close' if closed else 'open'}")
            return self.state()

    def set_view(self, view):
        with self._lock:
            self._require_security().set_view(view)
            self._log_player(f"view_{view}")
            return self.state()

    def set_camera(self, cam_id):
        with self._lock:
            self._require_security().set_camera(cam_id)
            self._log_player(f"cam_{cam_id}")
            return self.state()

    def scan_camera(self, cam_id):
        with self._lock:
            res = self._require_security().scan_camera(cam_id, self.tick, self.clock)
            self._log_player(f"scan_{cam_id}")
            return {"scan": res, "state": self.state()}

    def process_mic_audio(self, wav_bytes):
        with self._lock:
            res = self._require_security().process_mic_audio(wav_bytes, self.tick, self.clock)
            self._log_player("mic_audio")
            return {"mic": res, "state": self.state()}

    def inject_security_threat(self, unit_id):
        with self._lock:
            self._require_security().inject_threat(unit_id, self.tick, self.clock)
            self._log_event("inject_threat", unit_id)
            return self.state()

    def set_emotion_modifier(self, mod, label="neutral"):
        with self._lock:
            self._require_security().set_emotion_modifier(mod, label)
            return self.state()

    def set_night(self, night):
        with self._lock:
            sec = self._require_security()
            if night not in (1, 2, 3, 4):
                raise ValueError(f"Unknown night: {night}")
            sec.night = int(night)
            return self.reset(night=int(night))

    def set_vent_snare(self, cam_id):
        with self._lock:
            self._require_security().set_vent_snare(cam_id)
            self._log_player(f"snare_{cam_id or 'off'}")
            return self.state()

    def trigger_pulse(self, cam_id):
        with self._lock:
            res = self._require_security().trigger_pulse(cam_id, self.tick, self.clock)
            self._log_player(f"pulse_{cam_id}")
            return {"pulse": res, "state": self.state()}

    def set_rl_enabled(self, enabled):
        with self._lock:
            self._require_security().set_rl_enabled(enabled)
            return self.state()

    def set_habit_enabled(self, enabled):
        with self._lock:
            self._require_security().set_habit_enabled(enabled)
            return self.state()

    def state(self):
        with self._lock:
            keys = ["pump_id", "line", "machine_id", "model", "age", "status", "load_multiplier", "overdrive_ticks",
                    "replace_comp", "replace_ticks_left", "days_since", "errors_last_24h", "failure_probability_24h",
                    "tier", "failure_mode", "recommended_action", "recommended_comp", "contributions", "reasons",
                    "component_scores", "warnings", "counterfactual_branched", "baseline_failed"]
            pumps = {}
            for pid, p in self.pumps.items():
                d = {k: p[k] for k in keys}
                d["readings"] = [{k: r[k] for k in ["datetime"] + SENSORS} for r in p["buffer"]]
                d["baseline_failure_tick"] = p["actual_failure_step"]
                d["baseline_status"] = "failed" if p["baseline_failed"] else "ok"
                d["specs"], d["failure_doc"] = SPECS, FAILURE_DOC
                pumps[pid] = d
            out = {"shift_id": self.shift_id, "tick": self.tick, "n_ticks": N_TICKS, "clock": self.clock,
                   "status": self.status, "cause": self.cause, "frozen": self.frozen,
                   "room_temp_c": round(self.room_temp_c, 2), "thermal_warning": self.thermal_warning,
                   "throttle_pct": self.throttle_pct, "cooling_pct": self.cooling_pct,
                   "production_score": round(self.production_score, 2),
                   "reroute_source_line": self.reroute_source_line, "pumps": pumps,
                   "event_log": list(self.event_log), "totals": dict(self.totals), "blueprint": BLUEPRINT}
            ts = self.turbines.state() if self.turbines else None
            out.update({
                "oxygen_pct": ts["oxygen_pct"] if ts else 100.0,
                "min_oxygen_pct": ts["min_oxygen_pct"] if ts else 100.0,
                "oxygen_warning": ts["oxygen_warning"] if ts else False,
                "ventilation_pct": ts["ventilation_pct"] if ts else 100.0,
                "air_reroute_source": ts["air_reroute_source"] if ts else None,
                "turbines": ts["turbines"] if ts else {},
                "turbine_blueprint": ts["blueprint"] if ts else {},
                "security": self.security.state() if self.security else None,
            })
            return json.loads(json.dumps(out, default=_default))
