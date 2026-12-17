"""Train and benchmark the NightShift audio threat models on ESC-50 (official folds)."""
import json
import sys
import time
import warnings
import wave
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audio_features import (  # noqa: E402
    AMBIENT_SAFE, CATEGORY_TO_GROUP, DURATION, GROUP_TO_IDX, GROUPS, HALLWAY_THREATS,
    MAX_FRAMES, N_MELS, N_MFCC, OFFICE_NOISES, SELECTED_CATEGORIES, SR, TABULAR_FEATURES,
    SmallMelCNN, extract_log_mel, extract_tabular_features, load_audio, mel_preview_uint8,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")
MODEL_DIR = ROOT / "models" / "audio"
CLIP_DIR = MODEL_DIR / "clips"
FIG_DIR = ROOT / "reports" / "figures"
CV_FOLDS, TEST_FOLD, REPLAY_SR, LABELS = [1, 2, 3, 4], 5, SR, [0, 1, 2]


def make_classical(name):
    if name == "Dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "SVM_RBF":
        svc = SVC(C=3.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42)
        return Pipeline([("scaler", StandardScaler()), ("clf", svc)])
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    return LGBMClassifier(
        n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=10,
        class_weight="balanced", random_state=42, verbosity=-1, n_jobs=-1)


def spec_augment(xb, rng):
    xb = xb.clone()
    fill = xb.mean().item()
    for i in range(len(xb)):
        t, f = int(rng.integers(0, 17)), int(rng.integers(0, 9))
        t0 = int(rng.integers(0, xb.shape[3] - t + 1))
        f0 = int(rng.integers(0, xb.shape[2] - f + 1))
        xb[i, :, :, t0:t0 + t] = fill
        xb[i, :, f0:f0 + f, :] = fill
    return xb + 0.03 * torch.randn_like(xb)


def train_mel_cnn(X_tr, y_tr, epochs=22, batch_size=32, lr=1.5e-3, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmallMelCNN(n_classes=3, dropout=0.3)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, 2.0]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    model.train()
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(y_t)))
        for idx in order.split(batch_size):
            if len(idx) < 2:  # batch norm needs at least two samples
                continue
            opt.zero_grad()
            loss_fn(model(spec_augment(X_t[idx], rng)), y_t[idx]).backward()
            opt.step()
        sched.step()
    return model.eval()


def predict_mel_cnn(model, X):
    model.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        return torch.cat([torch.softmax(model(b), dim=1) for b in X_t.split(64)]).numpy()


def threat_pr_auc(y, proba):
    return float(average_precision_score((y != 0).astype(int), 1.0 - proba[:, 0]))


def macro_f1(y, pred, labels=LABELS):
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def evaluate_test(y, proba, n_boot=500, seed=42):
    pred = proba.argmax(1)
    rng = np.random.default_rng(seed)
    f1s, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        f1s.append(macro_f1(y[idx], pred[idx]))
        if (y[idx] != 0).any():
            aucs.append(threat_pr_auc(y[idx], proba[idx]))
    return {
        "macro_f1": macro_f1(y, pred),
        "macro_f1_ci95": np.percentile(f1s, [2.5, 97.5]).tolist(),
        "accuracy": float(accuracy_score(y, pred)),
        "threat_pr_auc": threat_pr_auc(y, proba),
        "threat_pr_auc_ci95": np.percentile(aucs, [2.5, 97.5]).tolist(),
        "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
    }


def export_replay_pool(test_df, mel_test, audio_dir):
    ambient = [c for c in AMBIENT_SAFE if c in SELECTED_CATEGORIES][:8]
    plan = [(c, 2) for c in HALLWAY_THREATS]
    plan += [(c, 2 if i == 0 else 1) for i, c in enumerate(OFFICE_NOISES)]
    plan += [(c, 1) for c in ambient]
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    clips = []
    for category, k in plan:
        for pos, row in test_df[test_df["category"] == category].sort_values("filename").head(k).iterrows():
            clip_id = f"clip_{len(clips) + 1:02d}_{category}"
            y, _ = load_audio(audio_dir / row["filename"], sr=REPLAY_SR, normalize=False)
            pcm = (np.clip(y, -1.0, 1.0) * 32767).astype("<i2")
            with wave.open(str(CLIP_DIR / f"{clip_id}.wav"), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(REPLAY_SR)
                wf.writeframes(pcm.tobytes())
            clips.append({
                "clip_id": clip_id, "wav_file": f"clips/{clip_id}.wav",
                "esc_filename": row["filename"], "true_category": category,
                "true_group": row["group"], "preview_mel": mel_preview_uint8(mel_test[pos]),
            })
    write_json(MODEL_DIR / "audio_replay_pool.json", {"fold": TEST_FOLD, "clips": clips})


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def save_figures(bench, cm, winner, test_df, mel_test):
    ax = bench.set_index("model")[["cv_macro_f1", "cv_threat_pr_auc"]].plot.bar(figsize=(9, 5), rot=15)
    ax.set(title="4-fold CV benchmark (ESC-50 folds 1-4)", ylim=(0, 1.05), xlabel="", ylabel="score")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "audio_benchmark_cv.png", dpi=150)
    plt.close("all")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(title=f"Fold-5 confusion matrix ({winner})", xlabel="predicted", ylabel="true")
    ax.set_xticks(LABELS, GROUPS, rotation=20)
    ax.set_yticks(LABELS, GROUPS)
    for i, j in np.ndindex(3, 3):
        ax.text(j, i, cm[i][j], ha="center", va="center",
                color="white" if cm[i][j] > np.max(cm) / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "audio_confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, category in zip(axes, ["footsteps", "coughing", "rain"]):
        pos = test_df.index[test_df["category"] == category][0]
        ax.imshow(mel_test[pos, 0], origin="lower", aspect="auto", cmap="magma")
        ax.set(title=category, xlabel="frame", ylabel="mel bin")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "audio_sample_spectrograms.png", dpi=150)
    plt.close(fig)


def main():
    esc_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "esc50" / "ESC-50-master"
    meta_path, audio_dir = esc_dir / "meta" / "esc50.csv", esc_dir / "audio"
    if not meta_path.exists():
        sys.exit(f"ESC-50 metadata not found: {meta_path}")
    for d in (MODEL_DIR, CLIP_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(meta_path)
    df = df[df["category"].isin(SELECTED_CATEGORIES)].reset_index(drop=True)
    df["group"] = df["category"].map(CATEGORY_TO_GROUP)
    df["y_group"] = df["group"].map(GROUP_TO_IDX).astype(int)
    dev, test = df[df["fold"].isin(CV_FOLDS)], df[df["fold"] == TEST_FOLD]
    assert (len(df), len(dev), len(test)) == (800, 640, 160), "unexpected split sizes"
    assert set(dev["src_file"]).isdisjoint(set(test["src_file"])), "source recording leakage"
    assert GROUPS[0] == "ambient_safe", "threat score expects ambient_safe at index 0"

    print(f"Extracting features for {len(df)} clips...")
    X_tab = np.zeros((len(df), len(TABULAR_FEATURES)), dtype=np.float32)
    X_mel = np.zeros((len(df), 1, N_MELS, MAX_FRAMES), dtype=np.float32)
    for i, filename in enumerate(df["filename"]):
        y, _ = load_audio(audio_dir / filename)
        feats = extract_tabular_features(y)
        X_tab[i] = [feats[f] for f in TABULAR_FEATURES]
        X_mel[i] = extract_log_mel(y)

    dev_i, test_i = dev.index.to_numpy(), test.index.to_numpy()
    y_dev, y_test = dev["y_group"].to_numpy(), test["y_group"].to_numpy()
    folds = dev["fold"].to_numpy()
    rows = []
    for name in ["Dummy", "SVM_RBF", "RandomForest", "LightGBM", "PyTorch_MelCNN"]:
        print(f"CV: {name}")
        X_dev = X_mel[dev_i] if name == "PyTorch_MelCNN" else X_tab[dev_i]
        oof, fit_time = np.zeros((len(y_dev), 3)), 0.0
        for val_fold in CV_FOLDS:
            tr, va = folds != val_fold, folds == val_fold
            start = time.perf_counter()
            if name == "PyTorch_MelCNN":
                model = train_mel_cnn(X_dev[tr], y_dev[tr])
            else:
                model = make_classical(name).fit(X_dev[tr], y_dev[tr])
            fit_time += time.perf_counter() - start
            oof[va] = (predict_mel_cnn(model, X_dev[va]) if name == "PyTorch_MelCNN"
                       else model.predict_proba(X_dev[va]))
        pred = oof.argmax(1)
        rows.append({"model": name, "cv_macro_f1": macro_f1(y_dev, pred),
                     "cv_accuracy": float(accuracy_score(y_dev, pred)),
                     "cv_threat_pr_auc": threat_pr_auc(y_dev, oof), "fit_time_s": fit_time})
    bench = pd.DataFrame(rows)
    bench.to_csv(ROOT / "reports" / "audio_benchmark.csv", index=False)

    scores = {r["model"]: r["cv_macro_f1"] for r in rows}
    best_name = max(["SVM_RBF", "RandomForest", "LightGBM"], key=scores.get)
    winner = "mel_cnn" if scores["PyTorch_MelCNN"] >= scores[best_name] else "mfcc"
    classical = make_classical(best_name).fit(X_tab[dev_i], y_dev)
    joblib.dump(classical, MODEL_DIR / "mfcc_threat.joblib")
    cnn = train_mel_cnn(X_mel[dev_i], y_dev)
    torch.save({"state_dict": cnn.state_dict(), "n_classes": 3, "dropout": 0.3, "groups": GROUPS,
                "n_mels": N_MELS, "max_frames": MAX_FRAMES}, MODEL_DIR / "mel_cnn.pt")
    results = {"classical": evaluate_test(y_test, classical.predict_proba(X_tab[test_i])),
               "mel_cnn": evaluate_test(y_test, predict_mel_cnn(cnn, X_mel[test_i]))}

    cue = Pipeline([("scaler", StandardScaler()), ("clf", SVC(
        C=4.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42))])
    cue.fit(X_tab[dev_i], dev["category"].to_numpy())
    cue_pred = cue.classes_[cue.predict_proba(X_tab[test_i]).argmax(1)]
    cue_metrics = {"cue_accuracy": float(accuracy_score(test["category"], cue_pred)),
                   "cue_macro_f1": macro_f1(test["category"], cue_pred, labels=cue.classes_)}
    joblib.dump(cue, MODEL_DIR / "cue_classifier.joblib")

    def run_clip(path):
        y, _ = load_audio(path)
        feats = extract_tabular_features(y)
        x = np.array([[feats[f] for f in TABULAR_FEATURES]], dtype=np.float32)
        if winner == "mel_cnn":
            predict_mel_cnn(cnn, extract_log_mel(y)[None])
        else:
            classical.predict_proba(x)
        cue.predict_proba(x)

    bench_files = test["filename"].iloc[np.linspace(0, len(test) - 1, 20).astype(int)]
    run_clip(audio_dir / bench_files.iloc[0])  # warm-up, not timed
    latencies = []
    for filename in bench_files:
        start = time.perf_counter()
        run_clip(audio_dir / filename)
        latencies.append((time.perf_counter() - start) * 1000.0)
    p95 = float(np.percentile(latencies, 95))

    stats = {f: {"mean": float(X_tab[dev_i, j].mean()), "std": float(X_tab[dev_i, j].std())}
             for j, f in enumerate(TABULAR_FEATURES)}
    write_json(MODEL_DIR / "schema.json", {
        "sr": SR, "duration": DURATION, "n_mels": N_MELS, "max_frames": MAX_FRAMES,
        "n_mfcc": N_MFCC, "tabular_features": TABULAR_FEATURES, "groups": GROUPS,
        "categories": SELECTED_CATEGORIES, "category_to_group": CATEGORY_TO_GROUP,
        "winner": winner, "classical_model": best_name,
        "thresholds": {"warn": 0.35, "critical": 0.70, "silence_rms": 0.008}, "stats": stats})
    write_json(MODEL_DIR / "metadata.json", {
        "version": "1.0.0", "splits": {"total": len(df), "dev": len(dev), "test": len(test)},
        "winner": winner, "classical_model": best_name, "cv_benchmark": rows,
        "fold5": results, "cue": cue_metrics, "p95_latency_ms": p95, "vram_mb": 0})

    mel_test = {pos: X_mel[pos] for pos in test_i}
    export_replay_pool(test, mel_test, audio_dir)
    winner_key = "mel_cnn" if winner == "mel_cnn" else "classical"
    save_figures(bench, results[winner_key]["confusion_matrix"], winner, test, X_mel)

    print("\n" + bench.to_string(index=False, float_format="%.3f"))
    for name, m in results.items():
        print(f"Fold-5 {name}: macro_f1={m['macro_f1']:.3f} accuracy={m['accuracy']:.3f} "
              f"threat_pr_auc={m['threat_pr_auc']:.3f}")
    print(f"Winner: {winner} | classical: {best_name} | p95 latency: {p95:.1f} ms")
    print(f"Cue: accuracy={cue_metrics['cue_accuracy']:.3f} macro_f1={cue_metrics['cue_macro_f1']:.3f}")


if __name__ == "__main__":
    main()
