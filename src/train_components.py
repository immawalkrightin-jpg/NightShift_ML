"""One calibrated model per component, so the 3D view can show which part to inspect.

Run: python src/train_components.py [pdm_folder]
"""
import json, os, sys
from pathlib import Path
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from features import COMPS, HORIZON, load, build_features, add_label

ROOT = Path(__file__).resolve().parent.parent
PATH = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PDM_DATA", str(ROOT / "data" / "pdm"))

t = load(PATH)
base = build_features(t)
features = [c for c in base.columns if c not in ("datetime", "machineID")]
numeric = [c for c in features if c != "model"]

def make_pipe():
    prep = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), numeric),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["model"])],
        verbose_feature_names_out=False).set_output(transform="pandas")
    clf = LGBMClassifier(class_weight="balanced", n_estimators=200, learning_rate=0.05, num_leaves=15,
                         reg_lambda=5, random_state=42, n_jobs=4, verbose=-1)
    return Pipeline([("prep", prep), ("clf", clf)])

models, report = {}, {}
for comp in COMPS:
    df = add_label(base, t["failures"][t["failures"]["failure"] == comp])
    df = df[df["datetime"].dt.hour % 3 == 0]

    def period(start, end):
        # drop the last 24h so labels never cross into the next period
        return df[(df["datetime"] >= start) & (df["datetime"] < pd.Timestamp(end) - HORIZON)]

    train = period("2015-01-01", "2015-09-01")
    calib = period("2015-09-01", "2015-10-01")
    valid = period("2015-10-01", "2015-11-01")
    test = df[df["datetime"] >= "2015-11-01"]     # add_label already dropped the unobserved last 24h

    pipe = make_pipe().fit(train[features], train["label"])
    model = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid").fit(calib[features], calib["label"])
    p_valid = model.predict_proba(valid[features])[:, 1]
    p_test = model.predict_proba(test[features])[:, 1]
    models[comp] = model
    report[comp] = {"pr_auc": float(average_precision_score(test["label"], p_test)),
                    "brier": float(brier_score_loss(test["label"], p_test)),
                    "val_pr_auc": float(average_precision_score(valid["label"], p_valid))}
    print(comp, {k: round(v, 5) for k, v in report[comp].items()}, "test chance", round(test["label"].mean(), 4))

joblib.dump(models, ROOT / "models" / "components.joblib")
meta_path = ROOT / "models" / "metadata.json"
meta = json.loads(meta_path.read_text())
meta["component_test_metrics"] = report
meta_path.write_text(json.dumps(meta, indent=2))
