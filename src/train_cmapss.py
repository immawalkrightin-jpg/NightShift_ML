"""Train, evaluate and export the C-MAPSS FD001 RUL model."""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss_features import (  # noqa: E402
    ACTIVE_SENSORS, ACTIVE_SETTINGS, RUL_CAP, SENSOR_LABELS, SUBSYSTEM_MAP,
    add_train_rul, build_cmapss_features, feature_columns, load_fd001, nasa_score,
)

REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
OUT = ROOT / "models" / "cmapss"
for d in (REPORTS, FIGS, OUT):
    d.mkdir(parents=True, exist_ok=True)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def lgbm(**kw):
    base = dict(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=30, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=4, verbose=-1)
    base.update(kw)
    return LGBMRegressor(**base)


def cv_eval(make, X, y, groups):
    rm, ma, ns, t0 = [], [], [], time.time()
    for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
        m = make()
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[va])
        rm.append(rmse(y.iloc[va], p))
        ma.append(float(mean_absolute_error(y.iloc[va], p)))
        ns.append(nasa_score(y.iloc[va], p))
    return {"cv_rmse": float(np.mean(rm)), "cv_rmse_std": float(np.std(rm)), "cv_mae": float(np.mean(ma)),
            "cv_nasa_score": float(np.mean(ns)), "fit_s": round(time.time() - t0, 2)}


def raw_rows(df, cols):
    return [{k: (int(r[k]) if k == "cycle" else round(float(r[k]), 4)) for k in cols} for _, r in df.iterrows()]


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CMAPSS_DATA", str(ROOT / "data" / "cmapss")))
    train_df, test_df, rul = load_fd001(folder)
    train_df = add_train_rul(train_df)
    train_feat = build_cmapss_features(train_df)
    train_feat["rul"] = train_df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)["rul"].to_numpy()
    test_feat = build_cmapss_features(test_df)
    FEATS = feature_columns(train_feat.drop(columns=["rul"]))
    X, y, groups = train_feat[FEATS], train_feat["rul"], train_feat["engine_id"]

    # benchmark
    models = {
        "dummy": lambda: DummyRegressor(strategy="mean"),
        "ridge": lambda: Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
        "random_forest": lambda: RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=5, n_jobs=4, random_state=42),
        "lightgbm": lambda: lgbm(),
    }
    bench = pd.DataFrame([{"model": n, **cv_eval(mk, X, y, groups)} for n, mk in models.items()])
    bench.to_csv(REPORTS / "cmapss_benchmark.csv", index=False)

    # tuning
    rows = []
    for nl, lr, rl in itertools.product((15, 31), (0.03, 0.05), (1.0, 5.0)):
        params = dict(num_leaves=nl, learning_rate=lr, reg_lambda=rl)
        rows.append({**params, **cv_eval(lambda p=params: lgbm(**p), X, y, groups)})
    tuning = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    tuning.to_csv(REPORTS / "cmapss_tuning_log.csv", index=False)
    # 6 candidates requested: keep the 6 best by CV RMSE
    tuning = tuning.head(6)
    best = tuning.iloc[0]
    best_params = {"num_leaves": int(best["num_leaves"]), "learning_rate": float(best["learning_rate"]), "reg_lambda": float(best["reg_lambda"])}

    # final fit + official test
    final_model = lgbm(**best_params).fit(X, y)
    last = test_feat.sort_values(["engine_id", "cycle"]).groupby("engine_id").tail(1).set_index("engine_id").sort_index()
    eids = last.index.to_numpy()
    y_raw = rul.loc[eids].to_numpy(dtype="float64")
    y_cap = np.clip(y_raw, None, RUL_CAP)
    pred = np.clip(final_model.predict(last[FEATS]), 0.0, float(RUL_CAP))
    metrics = {
        "test_rmse": rmse(y_raw, pred), "test_mae": float(mean_absolute_error(y_raw, pred)),
        "test_r2": float(r2_score(y_raw, pred)), "test_nasa_score": nasa_score(y_raw, pred),
        "test_rmse_capped": rmse(y_cap, pred),
    }
    rng = np.random.default_rng(42)
    br, bm = [], []
    for _ in range(200):
        idx = rng.integers(0, len(pred), len(pred))
        br.append(rmse(y_raw[idx], pred[idx]))
        bm.append(float(mean_absolute_error(y_raw[idx], pred[idx])))
    rmse_ci = [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))]
    mae_ci = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]

    explainer = shap.TreeExplainer(final_model)
    one = last[FEATS].iloc[[0]]
    lat = []
    for _ in range(30):
        t0 = time.perf_counter()
        final_model.predict(one)
        explainer.shap_values(one)
        lat.append((time.perf_counter() - t0) * 1000.0)
    latency = float(np.percentile(lat, 95))

    # figures
    plt.figure(figsize=(5, 5))
    plt.scatter(y_raw, pred, s=14, alpha=0.7)
    lim = [0, max(y_raw.max(), pred.max()) + 5]
    plt.plot(lim, lim, "k--", lw=1)
    plt.xlabel("Actual RUL"); plt.ylabel("Predicted RUL"); plt.title("FD001 test: predicted vs actual")
    plt.tight_layout(); plt.savefig(FIGS / "cmapss_pred_vs_true.png", dpi=130); plt.close()

    res = pred - y_raw
    plt.figure(figsize=(6, 4))
    plt.hist(res, bins=25, color="#4a78a8")
    plt.axvline(0, color="k", lw=1)
    plt.text(0.02, 0.95, "early (<0)", transform=plt.gca().transAxes, va="top")
    plt.text(0.98, 0.95, "late (>0)", transform=plt.gca().transAxes, va="top", ha="right")
    plt.xlabel("y_pred - y_true"); plt.ylabel("Engines"); plt.title("Residuals")
    plt.tight_layout(); plt.savefig(FIGS / "cmapss_residuals.png", dpi=130); plt.close()

    samp = X.sample(n=min(1500, len(X)), random_state=42)
    shap.summary_plot(explainer.shap_values(samp), samp, max_display=15, show=False)
    plt.tight_layout(); plt.savefig(FIGS / "cmapss_shap_global.png", dpi=130); plt.close()

    # export
    joblib.dump(final_model, OUT / "model.joblib")
    joblib.dump(explainer, OUT / "explainer.joblib")
    schema = {
        "features": FEATS, "active_sensors": ACTIVE_SENSORS, "active_settings": ACTIVE_SETTINGS, "rul_cap": RUL_CAP,
        "thresholds": {"warn_rul": 35.0, "critical_rul": 15.0},
        "stats": {s: {"mean": float(train_df[s].mean()), "std": float(train_df[s].std()), "label": SENSOR_LABELS[s]} for s in ACTIVE_SENSORS},
        "ranges": {s: [float(train_df[s].min()), float(train_df[s].max())] for s in ACTIVE_SENSORS},
        "subsystems": SUBSYSTEM_MAP,
    }
    (OUT / "schema.json").write_text(json.dumps(schema, indent=2))
    meta = {"version": "1.0.0", "dataset": "NASA C-MAPSS FD001", "best_params": best_params, "cv_best_rmse": float(best["cv_rmse"]),
            "test_metrics": metrics, "test_rmse_ci95": rmse_ci, "test_mae_ci95": mae_ci, "latency_p95_ms": latency,
            "feature_count": len(FEATS), "train_engines": 100, "test_engines": 100}
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))

    # replay pool
    raw_cols = ["cycle"] + ACTIVE_SETTINGS + ACTIVE_SENSORS
    lens = test_df.groupby("engine_id")["cycle"].max()
    elig = sorted([(float(rul.loc[e]), int(e)) for e in lens.index if lens.loc[e] >= 90 and rul.loc[e] <= 35])
    if len(elig) < 2:
        raise SystemExit("Not enough eligible replay engines")
    first = next((t for t in elig if t[0] <= 25), elig[0])
    second = next(t for t in elig if t[1] != first[1])
    healthy = next(int(e) for e in lens.index if rul.loc[e] >= 100 and lens.loc[e] >= 60 and int(e) not in (first[1], second[1]))
    turbines = []
    for (tid, line, room, stall), (r_final, eid) in zip(
        [("TURB-1", "A", "East Mechanical Wing", 14), ("TURB-2", "B", "NE Back Hall", 24)], [first, second]
    ):
        eng = test_df[test_df.engine_id == eid].sort_values("cycle")
        hist = eng.tail(min(len(eng), 90))
        turbines.append({
            "turbine_id": tid, "engine_id": eid, "air_line": line, "room": room, "actual_stall_step": stall,
            "true_final_rul": r_final, "start_offset": len(hist) - 1 - stall * 2,
            "history": raw_rows(hist, raw_cols),
            "healthy_baseline": raw_rows(test_df[test_df.engine_id == healthy].sort_values("cycle").head(60), raw_cols),
        })
    (OUT / "cmapss_replay_pool.json").write_text(json.dumps({"turbines": turbines}, separators=(",", ":")))

    print(bench.round(3).to_string(index=False))
    print("best", best_params, "cv_rmse", round(float(best["cv_rmse"]), 3))
    print({k: round(v, 3) for k, v in metrics.items()}, "latency_p95_ms", round(latency, 2))
    print("replay engines:", [(t["turbine_id"], t["engine_id"], t["true_final_rul"]) for t in turbines], "healthy", healthy)


if __name__ == "__main__":
    main()
