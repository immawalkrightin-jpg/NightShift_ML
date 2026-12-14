"""Build models/pdm_replay_pool.json: 4 Nov-Dec 2015 failure episodes + healthy baselines.

Usage: python src/build_replay_pool.py [PDM_FOLDER]   (or set env PDM_DATA)
Only Nov-Dec 2015 data is used (Jan-Oct is never touched).
"""
import json
import os
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import SENSORS, ERRORS, COMPS, load, build_features  # noqa: E402

START = "2015-11-01"
SLOTS = [("PUMP-A1", "A", "comp1", 10), ("PUMP-A2", "A", "comp2", 16),
         ("PUMP-B1", "B", "comp3", 22), ("PUMP-B2", "B", "comp4", 27)]
DS_COLS = [f"days_since_{c}" for c in COMPS]
HOUR = pd.Timedelta(hours=1)
BASE_LEN = 48


def row_dict(r):
    return {
        "datetime": r["datetime"].isoformat(),
        **{s: round(float(r[s]), 3) for s in SENSORS},
        "errors_24h": {e: int(r[e]) for e in ERRORS},
        "days_since": {c: round(float(r[f"days_since_{c}"]), 3) for c in COMPS},
    }


def window_ok(df, start, n):
    """df indexed by datetime; True if n consecutive hours from start exist, no NaN."""
    idx = pd.date_range(start, periods=n, freq="h")
    if not idx.isin(df.index).all():
        return None
    w = df.loc[idx]
    if w[DS_COLS + SENSORS].isna().any().any():
        return None
    return w


def find_baseline(model_int, by_mid, fail_times, mids_of_model, exclude):
    for mid in mids_of_model:
        if mid in exclude or mid not in by_mid:
            continue
        df = by_mid[mid]
        ft = fail_times.get(mid, [])
        for i in range(0, len(df) - BASE_LEN + 1, 6):
            s = df.index[i]
            e = s + (BASE_LEN - 1) * HOUR
            if any(s - 48 * HOUR <= f <= e + 48 * HOUR for f in ft):
                continue
            w = window_ok(df, s, BASE_LEN)
            if w is None or w[ERRORS].to_numpy().sum() != 0:
                continue
            return mid, [row_dict(r) for _, r in w.reset_index().iterrows()]
    return None, None


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PDM_DATA", str(ROOT / "data" / "pdm"))
    t = load(path)
    feat = build_features(t)
    feat["datetime"] = pd.to_datetime(feat["datetime"])
    feat = feat[feat["datetime"] >= START].copy()
    fail = t["failures"].copy()
    fail["datetime"] = pd.to_datetime(fail["datetime"])
    fail = fail[fail["datetime"] >= START]

    machines = {int(r.machineID): (str(r.model), int(r.age)) for r in t["machines"].itertuples()}
    by_mid = {int(m): g.sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
              for m, g in feat.groupby("machineID")}
    fail_times = {}
    for r in fail.itertuples():
        fail_times.setdefault(int(r.machineID), []).append(r.datetime)

    rng = random.Random(42)
    used_mids, used_models, episodes = set(), set(), []
    for pump_id, line, comp, step in SLOTS:
        cands = fail[fail["failure"] == comp][["datetime", "machineID"]].values.tolist()
        rng.shuffle(cands)
        chosen = None
        # pass 0: distinct model + machine; pass 1: distinct machine only
        for strict in (True, False):
            for t_fail, mid in cands:
                mid = int(mid)
                if mid in used_mids or mid not in by_mid or mid not in machines:
                    continue
                if strict and machines[mid][0] in used_models:
                    continue
                w = window_ok(by_mid[mid], t_fail - (24 + step) * HOUR, 37 + step)
                if w is not None:
                    chosen = (mid, t_fail, w)
                    break
            if chosen:
                break
        if not chosen:
            raise SystemExit(f"No valid Nov-Dec {comp} failure episode found for {pump_id}")
        mid, t_fail, w = chosen
        model_str, age = machines[mid]
        used_mids.add(mid)
        used_models.add(model_str)
        timeline = [row_dict(r) for _, r in w.reset_index().iterrows()]
        model_int = int(model_str[-1])
        same_model = [m for m, (ms, _) in machines.items() if ms == model_str]
        rng.shuffle(same_model)
        b_mid, baseline = find_baseline(model_int, by_mid, fail_times, same_model, {mid})
        if baseline is None:
            raise SystemExit(f"No healthy baseline found for {model_str}")
        episodes.append({"pump_id": pump_id, "line": line, "machine_id": mid, "model": model_str,
                         "age": age, "actual_failure_comp": comp, "actual_failure_step": step,
                         "timeline": timeline, "healthy_baseline": baseline})
        print(f"{pump_id} line {line}: machine {mid} ({model_str}, age {age}) {comp} fails at "
              f"{t_fail} (step {step}, {len(timeline)} rows); baseline machine {b_mid}")

    out = ROOT / "models" / "pdm_replay_pool.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"episodes": episodes}, f, separators=(",", ":"))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
