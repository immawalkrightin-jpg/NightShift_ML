# Model Card: NightShift_ML Predictive Models

Developer notes on what our trained models actually do, how they were validated, and where they should not be trusted.

---

## Part A: Coolant Pump 24h Failure Classifier (`Microsoft PdM`, `v2.0.0`)

### 1. Identity & Setup
- **Artifacts:** `models/model.joblib` (calibrated `LightGBM` pipeline), `models/components.joblib` (4 calibrated binary `LightGBM` pipelines for `comp1`-`comp4`), `models/explainer.joblib` (`shap.TreeExplainer`).
- **Task:** Binary classification predicting whether a pump records at least one component failure in `(t, t + 24h]`, scored every 3 hours from a 24h lookback window (`31` features: raw sensors, 3h/24h rolling mean & std, 24h error counts, days since last replacement, one-hot `model`, and `age`).
- **Selected Params (3-fold expanding-window CV on Jan-Aug):** `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=50`, `reg_lambda=5`, `class_weight="balanced"`.
- **Calibration:** Sigmoid (`CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")`) fit on September 2015. Chosen over isotonic for smooth probabilities (validation Brier tied at `0.00017` vs constant-rate floor `0.01768`).
- **Operating Tiers:** `warn = 0.20`, `critical = 0.80`.

### 2. Data & Split Hygiene
- **Source:** 5-table simulated schema matching Microsoft's Predictive Maintenance Modelling Guide (`data/pdm/`, SHA-256 hashes in `reports/data_card.csv`): 100 machines, 876,100 hourly readings, 3,919 errors, 3,286 replacements (from Jun 2014), 761 failures on 98 machines (Jan-Dec 2015).
- **Chronological Split (24h gap removed before every boundary):** Train Jan-Aug (`192,600` 3h rows, `1.96%` pos), Calibration Sep (`23,200`, `1.86%`), Validation Oct (`24,000`, `1.80%`), Test Nov-Dec (`48,300`, `1.85%`, `111` failure events).
- **Leakage & Cleaning:** `machineID` and `datetime` excluded; `failures` is labels-only; strict causal lookbacks verified by `tests/test_features.py::test_no_future_leakage`. Zero missing values, zero exact duplicates, zero unknown machine IDs, zero negative/frozen sensors. Outliers (0.3% to 1.7% of train) are kept because their failure rate is 3.5x to 6.5x higher than normal rows.

### 3. Nov-Dec Holdout Performance & Error Slices
- **At `t_warn = 0.20`:** PR-AUC `0.9985` (95% machine-bootstrap CI `0.9965` to `0.9998`), ROC-AUC `0.99997`, Precision `0.9878`, Recall `0.9955` (95% CI `0.9894` to `1.0000`), F1 `0.9916`, Brier `0.00039`.
- **At `t_crit = 0.80`:** Precision `0.9920`, Recall `0.9754`, F1 `0.9836`.
- **Events (`t_warn = 0.20`):** `111 / 111` caught (`1.000` event recall across every component), `24.0 h` median lead time, `3` false episodes (`0.0152` per machine-month).
- **Error breakdown by machine model (`t_warn = 0.20`):**
  - `model1`: `7,488` TN, `240` TP, `0` FP, `0` FN
  - `model2`: `8,014` TN, `193` TP, `1` FP, `3` FN
  - `model3`: `16,671` TN, `233` TP, `0` FP, `1` FN
  - `model4`: `15,222` TN, `224` TP, `10` FP, `0` FN
  *(All 4 FN rows sit inside failure windows still caught by neighboring alerts; `model4` collects 10 of 11 FP rows.)*
- **Calibrated component models (`models/components.joblib`, Test Nov-Dec):** `comp1` PR-AUC `0.9762` (Brier `0.00020`), `comp2` `1.0000` (`0.00000`), `comp3` `1.0000` (`0.00000`), `comp4` `0.9994` (`0.00004`).
- **Ablation (CV PR-AUC):** raw readings + model + age (`0.0982`) -> sensor stats only (`0.2520`) -> errors only (`0.6668`) -> without replacement ages (`0.9917`) -> all 31 features (`0.9972`).

### 4. PdM Caveats & Disclosures
1. **Simulated precursors:** Near-`0.999` PR-AUC comes from clean simulated sensor+error precursors. Dropping error logs plunges CV PR-AUC to `0.2520`.
2. **Threshold policy disclosure:** A fixed `0.20`/`0.80` policy replaced an earlier data-driven `0.99` critical cutoff after test had been viewed once, so the PdM test split is not strictly single-look.
3. **Fixed recording timestamps:** 743 of 761 failures are stamped `06:00` (18 at `03:00`); treat them as recorded times, not physical onset.
4. **SHAP log-odds:** `TreeSHAP` explains uncalibrated LightGBM log-odds, not calibrated percentages, and correlated 3h/24h windows share credit.
5. **Borderline presets:** `model3` and `model4` have no Sep-Oct row inside `[0.20, 0.80)`, so `/lab` marks their closest Sep-Oct windows (`0.835`, `0.854`) as `"borderline": true` rather than touching Nov-Dec test data.

---

## Part B: Ventilation Turbine RUL Regressor (`NASA C-MAPSS FD001`, `v1.0.0`)

### 1. Identity & Setup
- **Artifacts:** `models/cmapss/model.joblib` (`LGBMRegressor`), `models/cmapss/explainer.joblib` (`shap.TreeExplainer`), `models/cmapss/schema.json`, `models/cmapss/metadata.json`, `models/cmapss/cmapss_replay_pool.json`.
- **Task:** Regression predicting Remaining Useful Life (RUL in operating cycles) from strictly causal per-engine sensor histories (`73` features: `cycle`, 2 active settings, 14 active sensors + 5-cycle mean/std + 20-cycle mean + 5-vs-20 drift delta; 7 near-constant columns `setting3, s1, s5, s10, s16, s18, s19` pruned on train).
- **Target:** Piecewise-linear capped RUL (`RUL_cap = 125` cycles on train, reflecting healthy early-life plateau before degradation onset).
- **Selected Params (5-fold `GroupKFold` by `engine_id`):** `n_estimators=250`, `learning_rate=0.03`, `num_leaves=15`, `min_child_samples=30`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`.
- **Operating Tiers:** `warn_rul = 35` cycles, `critical_rul = 15` cycles.

### 2. Official Test Performance (`test_FD001.csv` + `RUL_FD001.csv`, 100 Unseen Engines)
- **CV Benchmark (5-fold `GroupKFold` RMSE):** Dummy `41.67` -> Ridge `18.00` -> Random Forest `15.44` (`87.7 s`) -> Tuned LightGBM **`14.66`** (`4.15 s`).
- **Official Holdout Test (last cycle per unseen test engine):**
  - **RMSE:** `16.30` cycles (95% engine-bootstrap CI `13.94` to `18.80`; `15.17` vs capped target)
  - **MAE:** `12.23` cycles (95% CI `10.26` to `14.67`)
  - **R²:** `0.846`
  - **NASA PHM08 Asymmetric Score:** `449.96` (penalizes late predictions harder than early warnings)
  - **Latency:** `6.79 ms` p95 (`predict + TreeSHAP` on CPU, `0 MB` GPU VRAM)
- **Figures:** `reports/figures/cmapss_pred_vs_true.png`, `cmapss_residuals.png`, `cmapss_shap_global.png`.

### 3. C-MAPSS Caveats & Intended Scope
- **Single operating regime (`FD001`):** Trained on `FD001` (sea-level condition, 1 fault mode). Do not assume zero-shot transfer to multi-condition subsets (`FD002`/`FD004`) without retraining and regime normalization.
- **Subsystem mapping:** Mapping the 14 C-MAPSS turbofan sensors onto `turbine_dynamo.glb`'s 4 blueprint zones (`intake`, `core`, `exhaust`, `cooling_pipes`) is a domain-grounded visualization grouping (`src/cmapss_features.py`), not ground-truth part-failure labels.
- **Not for real operations:** All models exist for academic ML evaluation and interactive control-room simulation; never use for real equipment control or safety interlocks.

---

## Part C: Security Acoustic Threat Classifier (`ESC-50`, `v1.0.0`)

### 1. Identity & Setup
- **Artifacts:** `models/audio/mel_cnn.pt` (`SmallMelCNN`, `23,715` params, `101 KB`), `models/audio/mfcc_threat.joblib` (`RandomForestClassifier` on 92 MFCC/spectral features), `models/audio/cue_classifier.joblib` (20-class `SVC` cue tagger), `models/audio/schema.json`, `models/audio/metadata.json`, `models/audio/audio_replay_pool.json` + 24 unseen Fold-5 WAVs (`models/audio/clips/`, `22050 Hz` mono).
- **Task:** 3-class threat classification (`ambient_safe`, `hallway_threat`, `office_noise`) plus 20-class cue tagging over a 20-class, `800`-clip subset of `ESC-50`:
  - `hallway_threat` (`200` clips): `footsteps`, `door_wood_knock`, `door_wood_creaks`, `glass_breaking`, `laughing`
  - `office_noise` (`200` clips): `breathing`, `coughing`, `sneezing`, `keyboard_typing`, `mouse_click`
  - `ambient_safe` (`400` clips): `rain`, `wind`, `clock_tick`, `water_drops`, `crickets`, `crackling_fire`, `washing_machine`, `vacuum_cleaner`, `thunderstorm`, `sea_waves`
- **Zero-Leakage Split:** Official ESC-50 folds group all clips from the same Freesound source recording (`src_file`). Development CV uses official Folds 1-4 (`640` clips); final test uses unseen Fold 5 (`160` clips, verified zero `src_file` overlap by `tests/test_audio.py`).
- **Features:** 92 tabular acoustic features (20 MFCCs + 20 delta-MFCCs mean/std + 6 spectral stats mean/std) vs. standardized `(1, 64, 128)` log-Mel spectrograms fed to `SmallMelCNN` (`3` Conv2d-BN-ReLU-Pool blocks + SpecAugment during training, class-weighted `CrossEntropyLoss`).

### 2. Official 4-Fold CV & Unseen Fold-5 Holdout Results
- **4-Fold CV (`640` clips, Folds 1-4):**
  - `Dummy`: Macro-F1 `0.222`, Accuracy `0.500`, Threat PR-AUC `0.500` (`0.02 s`)
  - `SVM_RBF` (MFCC): Macro-F1 `0.686`, Accuracy `0.728`, Threat PR-AUC `0.900` (`0.47 s`)
  - `LightGBM` (MFCC): Macro-F1 `0.688`, Accuracy `0.728`, Threat PR-AUC `0.927` (`4.51 s`)
  - `RandomForest` (MFCC): Macro-F1 `0.692`, Accuracy `0.727`, Threat PR-AUC `0.920` (`1.68 s`)
  - **`PyTorch_MelCNN` (selected by CV):** Macro-F1 **`0.736`**, Accuracy **`0.770`**, Threat PR-AUC **`0.943`** (`212.5 s` CPU)
- **Strictly Unseen Fold-5 Test (`160` clips):**
  - **`PyTorch_MelCNN` (`winner`):** Threat PR-AUC **`0.954`** (95% CI `0.920` to `0.979`), Macro-F1 `0.669`, Accuracy `0.725` (`72/80` safe clips right; `68/80` threat clips flagged; most errors swap `hallway_threat` vs. `office_noise`).
  - **`RandomForest` (MFCC):** Threat PR-AUC `0.922` (95% CI `0.856` to `0.969`), Macro-F1 **`0.747`**, Accuracy `0.769`.
  - **20-Class Cue Classifier (`SVC`):** Accuracy `0.569`, Macro-F1 `0.558` (11.4x lift over `0.05` random floor).
  - **Inference:** `91.6 ms` p95 on CPU (`0 MB` GPU VRAM).
- **Figures:** `reports/figures/audio_benchmark_cv.png`, `audio_confusion_matrix.png`, `audio_sample_spectrograms.png`.

### 3. Audio Caveats & Failure Modes
- **CNN vs. RF variance on small folds:** `PyTorch_MelCNN` won 4-fold CV cleanly (`0.736` vs. `0.692`) and posted the highest Fold-5 Threat PR-AUC (`0.954` vs. `0.922`), while `RandomForest` had higher Fold-5 3-way Macro-F1 (`0.747` vs. `0.669`) because `SmallMelCNN` sometimes confuses `hallway_threat` with `office_noise` (both are still threats). Both models stay served via `/predict/audio?model=mel_cnn|mfcc`.
- **Live microphone domain shift:** ESC-50 clips are 5-second Freesound recordings, whereas laptop microphones vary in room reverb and gain. A silence noise-floor gate (`silence_rms = 0.008`) prevents false alarms in quiet rooms, and Hallway Acoustic Scanner clips run live inference on real unseen Fold-5 ESC-50 audio so demonstrations stay repeatable even in noisy rooms.

---

## Part D: Animatronic Planning Brains (`v4.5`, CPU Dueling Double-DQN)

### 1. Identity & Setup
- **Artifacts:** `models/rl/freddy_dqn.pt`, `models/rl/lefty_dqn.pt`, `models/rl/mangle_dqn.pt` (`~43 KB` each, `~5.4K` params), `models/rl/schema.json`, `models/rl/metadata.json`, executed notebook `notebooks/rl_animatronic_planner.ipynb`.
- **Architecture & MDP:** Shared 14-feature observation encoder (`src/rl_policy.py`) + 5-action legal-masked Dueling MLP (`14 -> 64 -> 64 -> Value(1) + Advantage(5)`) trained via Double-DQN (`gamma = 0.96`, `lr = 1.2e-3`, Huber loss, soft target updates) for `1,200` episodes per animatronic in `NightShiftRLEnv` (`src/rl_env.py`) against 4 simulated guard archetypes (`balanced_guard`, `door_camper`, `cam_watcher`, `snare_specialist`).
- **Split Hygiene:** Strictly disjoint RNG seeds: Train `1000..2199`, Validation checkpoint selection `5000..5099` (`100` ep), Final Paired Held-Out Test `9000..9199` (`200` ep, 50 per guard archetype; verified by `tests/test_rl.py`).

### 2. Held-Out 200-Episode Paired Benchmark
- **Freddy Fazbear (`UNIT-01`):** Double-DQN win rate **`33.5%`** / mean reward `18.06` (`95% CI: 17.52 to 18.66`) vs. Random (`17.5%` / `12.70`) and v4.4 Heuristic (`33.0%` / `18.62`); reaches **`84%`** vs. `balanced_guard` and learns battery- and multi-door-aware feinting.
- **Lefty (`UNIT-03`):** Double-DQN win rate **`38.5%`** / mean reward **`18.56`** (`95% CI: 17.91 to 19.27`, **+4.34** over `14.22` Heuristic, **+6.19** over `12.37` Random); reaches **`94%`** vs. `balanced_guard` and adapts Floor-vs-Vent Q-values around closed doors and snares.
- **Mangle (`UNIT-04`):** Double-DQN win rate **`65.0%`** / mean reward **`20.97`** (`95% CI: 20.39 to 21.53`, **+15.0 pp win** and **+5.60 reward** over `50.0%` / `15.37` Heuristic); reaches **`96%`** vs. `snare_specialist` and **`72%`** vs. `cam_watcher` (Heuristic: `34%`).
- **Inference:** **`0.343 ms`** p95 on CPU (`0 MB` GPU VRAM).
- **Figures:** `reports/figures/rl_learning_curves.png`, `rl_policy_comparison.png`, `rl_qvalue_strategy_map.png`.

### 3. RL Caveats & Limitations
- **Sim-to-human gap:** Trained against 4 scripted guard archetypes rather than live human recordings. Because `NightShiftRLEnv` shares exact route topology, power drain, and action masking (`src/rl_policy.py`), policies transfer cleanly to live play without illegal moves or stalls, and can be toggled live via `POST /sim/security/rl`.

---

## Part E: Webcam Emotion Vision (`v5.0`, `RAF-DB` + Two-Stage `MobileNetV2`)

### 1. Identity & Setup
- **Artifacts:** `models/emotion/emotion_cnn.pt` (`9.52 MB` TorchScript CPU export), `models/emotion/schema.json`, `models/emotion/metadata.json`, Colab training notebook `notebooks/emotion_vision_cnn.ipynb`.
- **Dataset & Split Hygiene:** Official `RAF-DB` (`shuvoalok/raf-db-dataset`, 7 facial expressions: `surprise`, `fear`, `disgust`, `happy`, `sad`, `angry`, `neutral`). Official `train/` split 85%/15% stratified into `10,430` train and `1,841` validation images (used for checkpoint selection and temperature scaling); strictly held-out official `test/` split (`3,068` images) evaluated once at the end.
- **Training & Calibration:** Two-stage `MobileNetV2` (`ImageNet1K_V2` pretrained): 3 epochs frozen head warmup (val Acc `44.49%`, Macro-F1 `0.3413`) followed by 12 epochs full fine-tuning with inverse-sqrt class weights, label smoothing (`0.05`), `AdamW` + CosineAnnealingLR, and RandFlip/Rotation/ColorJitter/RandomErasing. Post-hoc Temperature Scaling fit on validation logits (`T = 0.9215`).

### 2. Strictly Held-Out Official Test Results (`n = 3,068`)
- **Top-1 Accuracy:** **`80.74%`** (`95% CI: 79.29% to 82.02%`)
- **Macro-F1 (7 classes):** **`0.7145`** (`95% CI: 0.6885 to 0.7353`)
- **Calibration (ECE):** raw `0.0378` -> temperature-scaled **`0.0251`**
- **Per-Class Test F1:** `happy` `91.7%`, `surprise` `79.1%`, `neutral` `78.6%`, `sad` `74.4%`, `angry` `73.4%`, `disgust` `52.7%`, `fear` `50.3%` (`22%` of true `fear` maps to `surprise`, giving **`72%`** combined high-alert recall for Nightmare Foxy's panic reflex).
- **Inference:** local CPU p50 **`28.5 ms`** / p95 **`35.5 ms`** (`0 MB` GPU VRAM), served via `src/emotion_vision.py`, `/predict/emotion`, and `/sim/security/emotion` (EMA-smoothed probability-weighted Foxy aggression modifier).
- **Figures:** `reports/figures/emotion_learning_curves.png`, `emotion_confusion_matrix.png`, `emotion_calibration_and_per_class.png`.

### 3. Emotion Vision Caveats & Privacy
- **Class imbalance on minority classes:** `fear` (`281` train) and `disgust` (`717` train) remain harder than `happy` (`4,772` train); probability-weighted modifier blending plus EMA smoothing prevent single-frame misclassifications from spiking gameplay abruptly.
- **Lighting & framing:** Dark rooms degrade webcam contrast; opt-in capture (`[C]` / Options) is disabled by default, runs strictly on localhost CPU, never writes raw webcam frames to disk, and immediately releases camera tracks on breach, shift end, toggle-off, or return to title.

---

## Part F: Player Habit Predictor & Online Adaptation (`v6.0`, Bonnie Blind-Spot Flanking)

- **Problem:** Predict the guard's next-tick attention and vulnerability state from live play telemetry (`data/logs/player_sessions.csv`) so Bonnie (`UNIT-02`) adapts to the player's actual habits mid-shift rather than following a static scripted loop.
- **Targets:**
  - **Left/Terminal 3-Class Head (`HABIT_CLASSES`):** `left_guarded` (`0`), `left_exposed` (`1`), `terminal_distracted` (`2`, Maintenance Terminal open with Left Door unsealed).
  - **Right-Hall Binary Head (`SGD_Right`):** whether the Right Hall is unsealed and unwatched on the next tick.
- **Data & Leakage Guard:** `3,198` real logged playtest rows collapsed into `1,175` strictly causal `tick -> tick + 1` transitions across `48` multi-tick shifts (`23` features combining current observable room state + 6-tick trailing rolling habit rates). Offline evaluation uses 5-fold shift-grouped `GroupKFold(groups=shift_id)`; online evaluation uses strict chronological test-then-train prequential holdout (first 75% shifts offline train, last 25% unseen live stream).
- **5-Fold Shift-Grouped CV Benchmark (`src/train_habit.py`):**

| Model | Accuracy | Macro-F1 | LogLoss | Blind-Spot ROC-AUC | Live `partial_fit` |
|---|---|---|---|---|---|
| `DummyMajority` | `0.663` | `0.266` | `4.656` | `0.500` | No |
| **`SGD_Online` (`alpha=0.025`, deployed)** | **`0.853`** | **`0.791`** | **`0.397`** | **`0.938`** | **Yes** |
| `LogReg_L2` | `0.857` | `0.802` | `0.388` | `0.940` | No |
| `RandomForest` | `0.857` | `0.798` | `0.386` | `0.939` | No |
| `LightGBM` | `0.847` | `0.782` | `0.421` | `0.933` | No |

- **Right-Hall Head (`SGD_Right`):** `87.1%` Accuracy, **`0.933`** ROC-AUC.
- **Online Adaptation (`partial_fit`, constant per-shift `eta0=0.05`):** Improves prequential holdout log-loss (`0.414 -> 0.412`), and under a 24-step mid-shift playstyle switch ramps `P(terminal_distracted)` from `0.027 -> 0.747` while frozen Static SGD stays at `0.027`. Live per-shift weights deep-copy the base artifact on `reset_shift()`, so live adaptation never corrupts the saved model on disk.
- **Bonnie Gameplay Integration (`src/security_sim.py`):** Maps live probabilities to `ambush` (`1.60x` observation surge into unprotected halls when `P(terminal_distracted) >= 0.45`), `flank_right` (pivots at `CAM_03` or `CAM_08` onto Right Hall `CAM_02 -> RIGHT_DOOR` when Left is camped and Right is exposed), `stalk_hold` (waits outside camped doors instead of wasting a block), or `pressure_left`.
- **Runtime & Hardware:** CPU-only scikit-learn `SGDClassifier` (`models/habit/{habit_sgd.joblib, right_sgd.joblib}`, `p50 = 0.556 ms`, `p95 = 0.956 ms`, `0 MB` GPU VRAM), exposed via `GET /habit/schema` and `POST /sim/security/habit`.
- **Artifacts & Figures:** `notebooks/player_habit_predictor.ipynb`, `reports/figures/habit_model_benchmark.png`, `reports/figures/habit_confusion_and_importance.png`, `reports/figures/habit_online_adaptation.png`.
