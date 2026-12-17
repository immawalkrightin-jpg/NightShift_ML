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
