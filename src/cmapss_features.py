"""C-MAPSS FD001 loading, causal feature engineering, scoring and SHAP narration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RUL_CAP = 125
ACTIVE_SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
ACTIVE_SETTINGS = ["setting1", "setting2"]
DROP_COLS = ["setting3", "s1", "s5", "s10", "s16", "s18", "s19"]

SENSOR_LABELS = {
    "s2": "LPC outlet temp (T24)",
    "s3": "HPC outlet temp (T30)",
    "s4": "LPT outlet temp (T50)",
    "s7": "HPC outlet pressure (P30)",
    "s8": "Physical fan speed (Nf)",
    "s9": "Physical core speed (Nc)",
    "s11": "HPC static pressure (Ps30)",
    "s12": "Fuel flow ratio (phi)",
    "s13": "Corrected fan speed (NRf)",
    "s14": "Corrected core speed (NRc)",
    "s15": "Bypass ratio (BPR)",
    "s17": "Bleed enthalpy (htBleed)",
    "s20": "HPT coolant bleed (W31)",
    "s21": "LPT coolant bleed (W32)",
}

# Blueprint subsystems of turbine_dynamo.glb -> linked sensors
SUBSYSTEM_MAP = {
    "intake": ["s2", "s8", "s13", "s15"],
    "core": ["s3", "s7", "s9", "s11", "s14", "s12"],
    "exhaust": ["s4", "s17"],
    "cooling_pipes": ["s20", "s21"],
}


def load_fd001(folder) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load train, test and true-RUL series (indexed by engine_id 1..100)."""
    folder = Path(folder)
    train = pd.read_csv(folder / "train_FD001.csv")
    test = pd.read_csv(folder / "test_FD001.csv")
    rul = pd.read_csv(folder / "RUL_FD001.csv")["RUL"].astype("float32")
    rul.index = pd.Index(range(1, len(rul) + 1), name="engine_id")
    rul.name = "RUL"
    return train, test, rul


def add_train_rul(train_df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Add capped piecewise-linear RUL label computed per engine."""
    df = train_df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["rul"] = (max_cycle - df["cycle"]).clip(upper=cap).astype("float32")
    return df


def build_cmapss_features(df: pd.DataFrame, sensors=ACTIVE_SENSORS, settings=ACTIVE_SETTINGS) -> pd.DataFrame:
    """Causal per-engine features: every value at cycle c uses only cycles <= c."""
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    out = {"engine_id": df["engine_id"].to_numpy(), "cycle": df["cycle"].to_numpy().astype("float32")}
    for c in settings:
        out[c] = df[c].to_numpy().astype("float32")
    grp = df.groupby("engine_id", sort=False)
    for s in sensors:
        out[s] = df[s].to_numpy().astype("float32")
        r5 = grp[s].rolling(5, min_periods=1)
        mean5 = r5.mean().reset_index(level=0, drop=True).sort_index()
        std5 = r5.std().reset_index(level=0, drop=True).sort_index().fillna(0.0)
        mean20 = grp[s].rolling(20, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
        out[f"{s}_mean_5"] = mean5.to_numpy().astype("float32")
        out[f"{s}_std_5"] = std5.to_numpy().astype("float32")
        out[f"{s}_mean_20"] = mean20.to_numpy().astype("float32")
        out[f"{s}_delta_20"] = (mean5 - mean20).to_numpy().astype("float32")
    feats = pd.DataFrame(out)
    feats = feats.fillna(0.0)
    cols = ["engine_id", "cycle"] + [c for c in feats.columns if c not in ("engine_id", "cycle")]
    return feats[cols]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("engine_id", "rul")]


def nasa_score(y_true, y_pred) -> float:
    """NASA PHM08 asymmetric score (lower is better; late predictions cost more)."""
    d = np.clip(np.asarray(y_pred, dtype="float64") - np.asarray(y_true, dtype="float64"), -200.0, 200.0)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def _base_name(feature: str) -> str:
    if feature == "cycle":
        return "cycle"
    if feature in ACTIVE_SETTINGS:
        return feature
    return feature.split("_")[0]


def turbine_reasons(features, shap_row, top: int = 3) -> list[str]:
    """Aggregate SHAP by base sensor and phrase the top contributors in plain English."""
    totals: dict[str, float] = {}
    for name, val in zip(list(features), np.asarray(shap_row, dtype="float64")):
        base = _base_name(str(name))
        totals[base] = totals.get(base, 0.0) + float(val)
    ranked = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
    reasons = []
    for base, val in ranked:
        if base == "cycle":
            label = "Operating cycles"
        elif base in ACTIVE_SETTINGS:
            label = "Operating setting"
        else:
            label = SENSOR_LABELS.get(base, base)
        verb = "reduced" if val < 0 else "extended"
        reasons.append(f"{label} {verb} predicted RUL.")
    return reasons
