"""Gate 0 for the PdM tables. Uses only data before 2015-09-01 (the training period)."""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from features import HORIZON, add_label, build_features, load

ROOT = Path(__file__).resolve().parent.parent
PATH = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PDM_DATA", str(ROOT / "data" / "pdm"))
tables = load(PATH)
for name, table in tables.items():
    print(f"{name:10s} rows {len(table):>7}  missing {int(table.isna().sum().sum())}  duplicates {int(table.duplicated().sum())}")
tel = tables["telemetry"]
gaps = tel.sort_values(["machineID", "datetime"]).groupby("machineID")["datetime"].diff().dropna()
print("non-hourly steps in telemetry:", int((gaps != pd.Timedelta("1h")).sum()))
assert (gaps == pd.Timedelta("1h")).all(), "Fix gaps or duplicates first: rolling windows assume hourly rows"

df = add_label(build_features(tables), tables["failures"])
df = df[df["datetime"].dt.hour % 3 == 0]          # one decision every 3 hours
train = df[df["datetime"] < pd.Timestamp("2015-09-01") - HORIZON]
X = train.drop(columns=["datetime", "machineID", "label"])
y = train["label"]
print(f"\ntraining rows {len(train)}  features {X.shape[1]}  positive rate {y.mean():.4f}")

def evaluate(target):
    pr, roc, base = [], [], []
    for start, end in [("2015-04-01", "2015-05-15"), ("2015-05-15", "2015-07-01"), ("2015-07-01", "2015-09-01")]:
        a = train["datetime"] < pd.Timestamp(start) - HORIZON          # 24h gap
        b = (train["datetime"] >= start) & (train["datetime"] < end)
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                           early_stopping=False, random_state=0)
        p = m.fit(X[a], target[a]).predict_proba(X[b])[:, 1]
        pr.append(average_precision_score(y[b], p))
        roc.append(roc_auc_score(y[b], p))
        base.append(y[b].mean())
    return np.mean(pr), np.mean(roc), np.mean(base)

shuffled = pd.Series(np.random.default_rng(0).permutation(y.values), index=y.index)
for name, target in (("real labels", y), ("shuffled labels", shuffled)):
    pr, roc, base = evaluate(target)
    print(f"{name:16s} PR-AUC {pr:.4f} (chance {base:.4f})  ROC-AUC {roc:.4f}")
    if name == "real labels":
        lift, score = pr / base, roc
verdict = "NO USABLE SIGNAL" if score < 0.55 and lift < 1.2 else "WEAK SIGNAL" if score < 0.70 else "SIGNAL PRESENT"
print(f"\nPR lift {lift:.1f}x -> {verdict}")
