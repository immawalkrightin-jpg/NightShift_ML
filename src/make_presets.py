"""Real example windows for every machine model. Every window lies inside September and October.

Run: python src/make_presets.py [pdm_folder]
"""
import json, os, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from features import SENSORS, ERRORS, COMPS, load, build_features

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "models"
PATH = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PDM_DATA", str(ROOT / "data" / "pdm"))

t = load(PATH)
df = build_features(t)
# start at Sep 1 23:00 so the 24 readings never reach into August; November and December are never used
df = df[(df["datetime"] >= "2015-09-01 23:00") & (df["datetime"] < "2015-11-01")]
model = joblib.load(M / "model.joblib")
features = json.loads((M / "schema.json").read_text())["features"]
th = json.loads((M / "thresholds.json").read_text())
df = df.assign(p=model.predict_proba(df[features])[:, 1])
tel = t["telemetry"].sort_values(["machineID", "datetime"])

def preset(r):
    w = tel[(tel["machineID"] == r["machineID"]) & (tel["datetime"] <= r["datetime"])
            & (tel["datetime"] > r["datetime"] - pd.Timedelta("24h"))]
    return {"model": f"model{int(r['model'])}", "age": int(r["age"]),
            "days_since_replacement": {c: float(r[f"days_since_{c}"]) for c in COMPS},
            "errors_last_24h": {e: int(r[e]) for e in ERRORS},
            "readings": json.loads(w[["datetime"] + SENSORS].to_json(orient="records", date_format="iso"))}

def closest(rows, target):
    return rows.iloc[int(np.argmin(np.abs(rows["p"].to_numpy() - target)))]

mid = (th["warn"] + th["critical"]) / 2
out = {}
for number in range(1, 5):
    d = df[df["model"] == number].dropna(subset=[f"days_since_{c}" for c in COMPS])
    if d.empty:
        raise SystemExit(f"model{number} has no usable Sep-Oct rows")
    bands = {"healthy": (d[d["p"] < th["warn"]], 0.0),
             "early_warning": (d[(d["p"] >= th["warn"]) & (d["p"] < th["critical"])], mid),
             "critical": (d[d["p"] >= th["critical"]], 1.0)}
    out[f"model{number}"] = {}
    for name, (rows, target) in bands.items():
        borderline = rows.empty
        if borderline:
            usable = d[(d["p"] >= 0.02) & (d["p"] < 0.98)]
            if name == "early_warning":
                r = closest(usable if len(usable) else d, mid)
            else:
                r = closest(d, target)
        else:
            r = closest(rows, target)
        item = preset(r)
        if borderline:
            item.update(probability=float(r["p"]), borderline=True)
        out[f"model{number}"][name] = item
        print(f"model{number} {name:13s} p={r['p']:.4f}{'  borderline' if borderline else ''}")
(M / "presets_by_model.json").write_text(json.dumps(out))
