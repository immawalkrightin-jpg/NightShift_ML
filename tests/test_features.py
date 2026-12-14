import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import build_features, load

MACHINES = 3
DAYS = 10
CUTOFF_DAY = 5


def data_folder():
    return Path(os.environ.get("PDM_DATA", ROOT / "data" / "pdm"))


@pytest.fixture(scope="module")
def tables():
    raw = load(data_folder())
    ids = sorted(raw["machines"]["machineID"].unique())[:MACHINES]
    start = raw["telemetry"]["datetime"].min()
    end = start + pd.Timedelta(days=DAYS)
    out = {}
    for name, df in raw.items():
        df = df[df["machineID"].isin(ids)]
        if "datetime" in df:
            df = df[df["datetime"] < end]
        out[name] = df.reset_index(drop=True)
    return out, start


def truncate(tables, t):
    out = dict(tables)
    for name in ("telemetry", "errors", "maint"):
        df = tables[name]
        out[name] = df[df["datetime"] <= t].reset_index(drop=True)
    return out


def test_no_future_leakage(tables):
    data, start = tables
    t = start + pd.Timedelta(days=CUTOFF_DAY)
    full = build_features(data)
    cut = build_features(truncate(data, t))
    a = full[full["datetime"] == t].sort_values("machineID").reset_index(drop=True)
    b = cut[cut["datetime"] == t].sort_values("machineID").reset_index(drop=True)
    assert len(a) == MACHINES
    assert len(b) == MACHINES
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_feature_columns_match_schema(tables):
    data, _ = tables
    schema = json.loads((ROOT / "models" / "schema.json").read_text())
    table = build_features(data)
    columns = [c for c in table.columns if c not in ("datetime", "machineID")]
    assert len(schema["features"]) == 31
    assert len(columns) == 31
    assert sorted(columns) == sorted(schema["features"])
