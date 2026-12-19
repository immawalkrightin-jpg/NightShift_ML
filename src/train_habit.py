"""Train and benchmark the player habit models (CPU only).

Benchmarks 5 models with shift-grouped 5-fold CV, runs an online prequential
partial_fit adaptation experiment, exports 3 figures, and saves the CPU SGD
artifact bundle to models/habit/.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from joblib import dump  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression, SGDClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

if __package__:
    from .player_habit import (
        HABIT_CLASSES,
        HABIT_FEATURES,
        build_dataset_from_csv,
        PlayerHabitPredictor,
    )
else:
    from player_habit import (
        HABIT_CLASSES,
        HABIT_FEATURES,
        build_dataset_from_csv,
        PlayerHabitPredictor,
    )

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "logs" / "player_sessions.csv"
OUT_DIR = ROOT / "models" / "habit"
FIG_DIR = ROOT / "reports" / "figures"

N_CLASSES = 3
CLASS_IDS = [0, 1, 2]
EPS = 1e-6


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _model_zoo() -> dict:
    return {
        "DummyMajority": DummyClassifier(strategy="most_frequent"),
        "SGD_Online": make_pipeline(
            StandardScaler(),
            SGDClassifier(loss="log_loss", alpha=0.025, max_iter=600, random_state=42),
        ),
        "LogReg_L2": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=600, C=0.5, random_state=42),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=160, max_depth=6, random_state=42
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=120,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            verbose=-1,
            random_state=42,
        ),
    }


def _full_proba(model, X, n_classes: int = N_CLASSES) -> np.ndarray:
    """predict_proba mapped onto a fixed (N, n_classes) column layout."""
    raw = np.asarray(model.predict_proba(X), dtype=float)
    classes = np.asarray(model.classes_).astype(int)
    out = np.zeros((raw.shape[0], n_classes), dtype=float)
    for j, c in enumerate(classes):
        if 0 <= c < n_classes:
            out[:, c] = raw[:, j]
    return out


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    return np.clip(probs, EPS, 1.0 - EPS)


def _safe_logloss(probs: np.ndarray, y: np.ndarray) -> float:
    return float(log_loss(y, _clip_probs(probs), labels=CLASS_IDS))


def _step_logloss(p_row: np.ndarray, y_i: int) -> float:
    return float(-np.log(np.clip(p_row[y_i], EPS, 1.0)))


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj


def _write_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(payload), fh, indent=2, ensure_ascii=False)


def _new_sgd_pipe(max_iter: int = 600):
    return make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="log_loss", alpha=0.025, max_iter=max_iter, random_state=42),
    )


def _ordered_unique(values) -> list:
    """Unique values in order of first appearance (chronological stream order)."""
    seen = set()
    ordered = []
    for v in values:
        if v not in seen:
            seen.add(v)
            ordered.append(v)
    return ordered


# ---------------------------------------------------------------------------
# online prequential adaptation
# ---------------------------------------------------------------------------
def _prequential_holdout(X, y_left, groups) -> dict:
    shift_order = _ordered_unique(groups)
    n_shifts = len(shift_order)
    cut = max(1, min(n_shifts - 1, int(round(0.75 * n_shifts))))
    train_shifts = set(shift_order[:cut])
    groups_arr = np.asarray(groups)
    train_mask = np.array([g in train_shifts for g in groups_arr])
    test_idx = np.where(~train_mask)[0]

    static_clf = _new_sgd_pipe(600)
    static_clf.fit(X[train_mask], y_left[train_mask])
    online_clf = copy.deepcopy(static_clf)

    scaler = online_clf[0]
    online_sgd = online_clf[-1]
    online_sgd.learning_rate = "constant"
    online_sgd.eta0 = 0.03
    static_scaler = static_clf[0]
    static_sgd = static_clf[-1]

    static_hits, online_hits = [], []
    static_ll, online_ll = [], []
    for i in test_idx:
        z_i = scaler.transform(X[i : i + 1])
        y_i = int(y_left[i])

        p_static = _full_proba(static_sgd, static_scaler.transform(X[i : i + 1]))[0]
        p_online = _full_proba(online_sgd, z_i)[0]
        static_hits.append(float(int(np.argmax(p_static)) == y_i))
        online_hits.append(float(int(np.argmax(p_online)) == y_i))
        static_ll.append(_step_logloss(p_static, y_i))
        online_ll.append(_step_logloss(p_online, y_i))

        # test-then-train: update only AFTER predicting
        online_sgd.partial_fit(z_i, [y_i], classes=CLASS_IDS)

    steps = np.arange(1, len(test_idx) + 1, dtype=float)
    static_cum = np.cumsum(static_hits) / steps
    online_cum = np.cumsum(online_hits) / steps

    return {
        "static_clf": static_clf,
        "n_train_shifts": int(cut),
        "n_holdout_shifts": int(n_shifts - cut),
        "n_holdout_steps": int(len(test_idx)),
        "static_acc": float(np.mean(static_hits)) if static_hits else float("nan"),
        "online_acc": float(np.mean(online_hits)) if online_hits else float("nan"),
        "static_logloss": float(np.mean(static_ll)) if static_ll else float("nan"),
        "online_logloss": float(np.mean(online_ll)) if online_ll else float("nan"),
        "static_cum_acc": static_cum,
        "online_cum_acc": online_cum,
    }


def _midshift_probe(static_clf, X, y_left, n_steps: int = 24) -> dict:
    """A player who camps the left door, then suddenly stays in Terminal.

    Samples keep the Terminal-distracted profile (y = 2) but start with a high
    recent_left_door_rate from earlier camping, so the static model initially
    predicts left_guarded. The online model is updated after each prediction.
    """
    feats = list(HABIT_FEATURES)
    guarded_rows = X[y_left == 0]
    term_rows = X[y_left == 2]
    base_term = term_rows.mean(axis=0) if len(term_rows) else X.mean(axis=0)
    base_guard = guarded_rows.mean(axis=0) if len(guarded_rows) else X.mean(axis=0)

    probe = np.tile(0.45 * base_guard + 0.55 * base_term, (n_steps, 1)).astype(float)
    if "recent_left_door_rate" in feats:
        j = feats.index("recent_left_door_rate")
        high = float(base_guard[j])
        if len(guarded_rows):
            high = max(high, float(np.percentile(guarded_rows[:, j], 85)))
        probe[:, j] = high

    static_scaler, static_sgd = static_clf[0], static_clf[-1]
    online_clf = copy.deepcopy(static_clf)
    online_scaler, online_sgd = online_clf[0], online_clf[-1]
    online_sgd.learning_rate = "constant"
    online_sgd.eta0 = 0.08

    static_p, online_p = [], []
    for k in range(n_steps):
        x_k = probe[k : k + 1]
        p_s = _full_proba(static_sgd, static_scaler.transform(x_k))[0]
        z_k = online_scaler.transform(x_k)
        p_o = _full_proba(online_sgd, z_k)[0]
        static_p.append(float(p_s[2]))
        online_p.append(float(p_o[2]))
        online_sgd.partial_fit(z_k, [2], classes=CLASS_IDS)

    return {"static_p_term": static_p, "online_p_term": online_p}


# ---------------------------------------------------------------------------
# main routine
# ---------------------------------------------------------------------------
def train_and_benchmark(
    csv_path=DEFAULT_CSV, out_dir=OUT_DIR, fig_dir=FIG_DIR, save_figures=True
) -> dict:
    out_dir = Path(out_dir)
    fig_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y_left, y_right, groups, frame = build_dataset_from_csv(csv_path)
    X = np.asarray(X, dtype=float)
    y_left = np.asarray(y_left).astype(int)
    y_right = np.asarray(y_right).astype(int)
    groups = np.asarray(groups)

    n_groups = len(np.unique(groups))
    if len(X) < 30 or n_groups < 5:
        raise ValueError(
            f"Not enough data: need >= 30 rows and >= 5 shifts, "
            f"got {len(X)} rows and {n_groups} shifts."
        )

    n_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X, y_left, groups))
    y_blind = (y_left > 0).astype(int)

    # ---- 5-model grouped CV benchmark ------------------------------------
    results = {}
    sgd_oof_preds = None
    sgd_oof_probs = None
    for name, template in _model_zoo().items():
        preds = np.zeros(len(X), dtype=int)
        probs = np.zeros((len(X), N_CLASSES), dtype=float)
        for tr, te in splits:
            model = copy.deepcopy(template)
            model.fit(X[tr], y_left[tr])
            preds[te] = np.asarray(model.predict(X[te])).astype(int)
            probs[te] = _full_proba(model, X[te])
        probs_c = _clip_probs(probs)
        results[name] = {
            "accuracy": float(accuracy_score(y_left, preds)),
            "macro_f1": float(f1_score(y_left, preds, average="macro")),
            "log_loss": float(log_loss(y_left, probs_c, labels=CLASS_IDS)),
            "blindspot_roc_auc": float(roc_auc_score(y_blind, 1.0 - probs[:, 0])),
        }
        if name == "SGD_Online":
            sgd_oof_preds = preds.copy()
            sgd_oof_probs = probs.copy()

    # ---- Right-Hall blindspot binary head --------------------------------
    r_preds = np.zeros(len(X), dtype=int)
    r_probs = np.zeros(len(X), dtype=float)
    for tr, te in splits:
        m = _new_sgd_pipe(600)
        m.fit(X[tr], y_right[tr])
        r_preds[te] = np.asarray(m.predict(X[te])).astype(int)
        p = _full_proba(m, X[te], n_classes=2)
        r_probs[te] = p[:, 1]
    right_metrics = {
        "right_accuracy": float(accuracy_score(y_right, r_preds)),
        "right_roc_auc": float(roc_auc_score(y_right, r_probs)),
    }
    results["SGD_Right"] = right_metrics

    # ---- online prequential adaptation -----------------------------------
    preq = _prequential_holdout(X, y_left, groups)
    probe = _midshift_probe(preq["static_clf"], X, y_left, n_steps=24)

    # ---- final production models -----------------------------------------
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    left_sgd = SGDClassifier(
        loss="log_loss", alpha=0.025, max_iter=800, random_state=42
    ).fit(Z, y_left)
    right_sgd = SGDClassifier(
        loss="log_loss", alpha=0.025, max_iter=800, random_state=42
    ).fit(Z, y_right)

    dump({"scaler": scaler, "clf": left_sgd}, out_dir / "habit_sgd.joblib")
    dump({"scaler": scaler, "clf": right_sgd}, out_dir / "right_sgd.joblib")

    feature_names = list(HABIT_FEATURES)
    class_names = list(HABIT_CLASSES)
    schema = {
        "features": feature_names,
        "feature_names": feature_names,
        "classes": class_names,
        "class_names": class_names,
        "n_features": len(feature_names),
        "artifacts": {"left": "habit_sgd.joblib", "right": "right_sgd.joblib"},
    }
    _write_json(out_dir / "schema.json", schema)

    # ---- CPU inference latency -------------------------------------------
    latency = {"p50_ms": None, "p95_ms": None}
    try:
        predictor = PlayerHabitPredictor(out_dir)
        timings = []
        for i in range(200):
            t0 = time.perf_counter()
            predictor.predict_from_features(X[i % len(X)])
            timings.append((time.perf_counter() - t0) * 1000.0)
        latency = {
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
        }
    except Exception as exc:  # keep training artifacts even if latency probe fails
        print(f"[warn] latency measurement failed: {exc!r}")

    # ---- top 12 signed coefficients for terminal_distracted --------------
    coef_term = np.asarray(left_sgd.coef_)[2] if left_sgd.coef_.shape[0] > 2 else np.zeros(len(feature_names))
    order = np.argsort(-np.abs(coef_term))[:12]
    top_features = [
        {"feature": feature_names[int(j)], "weight": float(coef_term[int(j)])}
        for j in order
    ]

    schema["latency"] = latency
    schema["top_features"] = top_features
    _write_json(out_dir / "schema.json", schema)

    metadata = {
        "n_samples": int(len(X)),
        "n_shifts": int(n_groups),
        "n_splits": int(n_splits),
        "class_names": class_names,
        "class_counts_left": {
            str(c): int((y_left == c).sum()) for c in CLASS_IDS
        },
        "right_positive_rate": float(np.mean(y_right)),
        "cv_results": results,
        "online_adaptation": {
            "n_train_shifts": preq["n_train_shifts"],
            "n_holdout_shifts": preq["n_holdout_shifts"],
            "n_holdout_steps": preq["n_holdout_steps"],
            "static_acc": preq["static_acc"],
            "online_acc": preq["online_acc"],
            "static_logloss": preq["static_logloss"],
            "online_logloss": preq["online_logloss"],
            "static_cum_acc": preq["static_cum_acc"],
            "online_cum_acc": preq["online_cum_acc"],
            "midshift_static_p_term": probe["static_p_term"],
            "midshift_online_p_term": probe["online_p_term"],
        },
        "latency": latency,
        "top_features": top_features,
        "artifacts": {
            "habit_sgd": "habit_sgd.joblib",
            "right_sgd": "right_sgd.joblib",
        },
    }
    _write_json(out_dir / "metadata.json", metadata)

    # ---- figures ---------------------------------------------------------
    if save_figures:
        fig_dir.mkdir(parents=True, exist_ok=True)
        _plot_benchmark(results, fig_dir / "habit_model_benchmark.png")
        _plot_confusion_importance(
            y_left,
            sgd_oof_preds,
            class_names,
            top_features,
            fig_dir / "habit_confusion_and_importance.png",
        )
        _plot_online(preq, probe, fig_dir / "habit_online_adaptation.png")

    # ---- summary ---------------------------------------------------------
    print(f"Samples: {len(X)} | Shifts: {n_groups} | Folds: {n_splits}")
    header = f"{'Model':<15}{'Acc':>8}{'MacroF1':>10}{'LogLoss':>10}{'BlindAUC':>10}"
    print(header)
    print("-" * len(header))
    for name in ["DummyMajority", "SGD_Online", "LogReg_L2", "RandomForest", "LightGBM"]:
        r = results[name]
        print(
            f"{name:<15}{r['accuracy']:>8.3f}{r['macro_f1']:>10.3f}"
            f"{r['log_loss']:>10.3f}{r['blindspot_roc_auc']:>10.3f}"
        )
    print(
        f"SGD_Right       acc={right_metrics['right_accuracy']:.3f} "
        f"auc={right_metrics['right_roc_auc']:.3f}"
    )
    print(
        f"Prequential holdout ({preq['n_holdout_steps']} steps): "
        f"static acc={preq['static_acc']:.3f} online acc={preq['online_acc']:.3f} | "
        f"static ll={preq['static_logloss']:.3f} online ll={preq['online_logloss']:.3f}"
    )
    print(
        f"Mid-shift P(terminal) k=0 -> k=23: "
        f"static {probe['static_p_term'][0]:.3f} -> {probe['static_p_term'][-1]:.3f}, "
        f"online {probe['online_p_term'][0]:.3f} -> {probe['online_p_term'][-1]:.3f}"
    )
    if latency["p50_ms"] is not None:
        print(f"Latency: p50={latency['p50_ms']:.3f} ms p95={latency['p95_ms']:.3f} ms")
    print(f"Artifacts: {out_dir}")

    return metadata


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------
def _plot_benchmark(results: dict, path: Path) -> None:
    names = ["DummyMajority", "SGD_Online", "LogReg_L2", "RandomForest", "LightGBM"]
    f1s = [results[n]["macro_f1"] for n in names]
    aucs = [results[n]["blindspot_roc_auc"] for n in names]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w / 2, f1s, w, label="Macro-F1", color="#4C72B0")
    b2 = ax.bar(x + w / 2, aucs, w, label="Blind-Spot ROC-AUC", color="#DD8452")
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.01,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Player habit models: shift-grouped CV benchmark")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_confusion_importance(y_true, y_pred, class_names, top_features, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS).astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(N_CLASSES))
    ax1.set_yticks(range(N_CLASSES))
    ax1.set_xticklabels(class_names, rotation=20, ha="right")
    ax1.set_yticklabels(class_names)
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")
    ax1.set_title("SGD_Online OOF confusion (row normalized)")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax1.text(
                j,
                i,
                f"{cm_norm[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    names = [t["feature"] for t in top_features][::-1]
    weights = [t["weight"] for t in top_features][::-1]
    colors = ["#C44E52" if w > 0 else "#4C72B0" for w in weights]
    ax2.barh(names, weights, color=colors)
    ax2.axvline(0.0, color="black", linewidth=0.8)
    ax2.set_xlabel("Signed weight (standardized features)")
    ax2.set_title("Top 12 weights: terminal_distracted")
    ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_online(preq: dict, probe: dict, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    steps = np.arange(1, len(preq["static_cum_acc"]) + 1)
    ax1.plot(steps, preq["static_cum_acc"], label="Static SGD", color="#4C72B0")
    ax1.plot(steps, preq["online_cum_acc"], label="Online partial_fit", color="#DD8452")
    ax1.set_xlabel("Holdout step (chronological)")
    ax1.set_ylabel("Cumulative accuracy")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Prequential holdout: cumulative accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    k = np.arange(len(probe["static_p_term"]))
    ax2.plot(k, probe["static_p_term"], marker="o", ms=3, label="Static SGD", color="#4C72B0")
    ax2.plot(
        k,
        probe["online_p_term"],
        marker="o",
        ms=3,
        label="Online partial_fit",
        color="#DD8452",
    )
    ax2.set_xlabel("Step k after playstyle switch")
    ax2.set_ylabel("P(terminal_distracted)")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Mid-shift playstyle switch (24 steps)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    train_and_benchmark()
