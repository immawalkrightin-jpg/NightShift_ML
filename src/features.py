"""Builds one feature table from the five PdM files. Used by notebooks now and the API later."""
from pathlib import Path
import pandas as pd

SENSORS = ["volt", "rotate", "pressure", "vibration"]
ERRORS = [f"error{i}" for i in range(1, 6)]
COMPS = [f"comp{i}" for i in range(1, 5)]
HORIZON = pd.Timedelta("24h")

def load(folder):
    def read(name):
        df = pd.read_csv(Path(folder) / f"PdM_{name}.csv")
        if "datetime" in df:
            df["datetime"] = pd.to_datetime(df["datetime"]).astype("datetime64[ns]")
        return df
    return {n: read(n) for n in ["telemetry", "errors", "maint", "failures", "machines"]}

def build_features(t):
    """One row per machine-hour. Every feature uses data at or before that hour."""
    df = t["telemetry"].sort_values(["machineID", "datetime"]).reset_index(drop=True)
    df[SENSORS] = df[SENSORS].astype("float32")
    grouped = df.groupby("machineID")[SENSORS]
    for hours in (3, 24):
        roll = grouped.rolling(hours)
        for stat, values in (("mean", roll.mean()), ("std", roll.std())):
            values = values.reset_index(level=0, drop=True).astype("float32")
            df = df.join(values.add_suffix(f"_{stat}_{hours}h"))

    counts = pd.crosstab([t["errors"]["machineID"], t["errors"]["datetime"]], t["errors"]["errorID"])
    counts = counts.reindex(columns=ERRORS, fill_value=0).reset_index()
    df = df.merge(counts, on=["machineID", "datetime"], how="left")
    df[ERRORS] = df[ERRORS].fillna(0)
    totals = df.groupby("machineID")[ERRORS].rolling(24, min_periods=1).sum()
    df[ERRORS] = totals.reset_index(level=0, drop=True).astype("float32")

    df = df.sort_values(["datetime", "machineID"])
    for comp in COMPS:
        done = t["maint"].loc[t["maint"]["comp"] == comp, ["datetime", "machineID"]].copy()
        done["last"] = done["datetime"]
        df = pd.merge_asof(df, done.sort_values("datetime"), on="datetime", by="machineID")
        df[f"days_since_{comp}"] = ((df["datetime"] - df.pop("last")).dt.total_seconds() / 86400).astype("float32")

    df = df.merge(t["machines"], on="machineID", how="left")
    df["model"] = df["model"].str.replace("model", "").astype("int8")
    return df.sort_values(["machineID", "datetime"]).reset_index(drop=True)

def add_label(df, failures):
    """label = 1 if a failure is recorded in (t, t + 24h]."""
    nxt = failures[["datetime", "machineID"]].drop_duplicates().copy()
    nxt["next_failure"] = nxt["datetime"]
    out = pd.merge_asof(df.sort_values("datetime"), nxt.sort_values("datetime"), on="datetime",
                        by="machineID", direction="forward", allow_exact_matches=False)
    out["label"] = ((out.pop("next_failure") - out["datetime"]) <= HORIZON).astype("int8")
    # drop warm-up rows and rows whose 24h future is not fully observed
    out = out.dropna(subset=["volt_std_24h"])
    out = out[out["datetime"] <= out["datetime"].max() - HORIZON]
    return out.sort_values(["datetime", "machineID"]).reset_index(drop=True)
