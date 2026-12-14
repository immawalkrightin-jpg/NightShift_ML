# Machine Failure Early Warning System: Execution Plan

## 0. Read first: Gate 0

Found in the data dictionary and the first 59 data rows (not the full file):

- The data dictionary has no real descriptions. Every entry reads "Description for <column>".
- `Failure_Flag` and `Failure_Type` disagree. Many rows have flag 0 with a named failure, and at least one has flag 1 with `None`.
- `Power_kW` does not follow from the other readings. Row 1: torque x speed gives about 166 kW and V x I about 17 kW, but the recorded value is 223 kW.

These suggest the columns may have been generated independently of each other. This is a hypothesis until tested on the full file. Run this before any other work:

    python src/signal_check.py

| Verdict | Action |
|---|---|
| Signal present | Follow the plan as written |
| Weak | Build it, label it a demonstration, drop the performance targets |
| No usable signal | Choose A or B below and agree it with your supervisor |

- **A. Keep this dataset.** Deliver the full pipeline and app, report that the labels cannot be predicted, and mark the app "demo, not for operational use".
- **B. Change dataset.** AI4I 2020 (UCI, id 601; 10,000 rows, synthetic, CC BY 4.0) is a well-known alternative. The architecture stays, but the schema and features change.

Do not recover performance by adding leakage columns or inventing labels without saying so. More tuning or SMOTE cannot create signal.

## 1. Architecture and data flow

    OFFLINE (notebooks + src)
    CSV -> load and validate -> clean -> split by Machine_ID (train / calib / val / test)
        -> Pipeline[FeatureBuilder -> ColumnTransformer -> model]   fit on train
        -> calibrate on calib -> choose thresholds on val -> score test once
        -> models/: model.joblib, explainer.joblib, schema.json, thresholds.json, metadata.json

    ONLINE (one local process)
    Browser (HTML/CSS/JS) --fetch JSON--> FastAPI
        -> Pydantic validation -> same FeatureBuilder and pipeline
        -> calibrated probability -> tier -> SHAP reason codes -> JSON
        -> gauge, status badge, contribution chart

FastAPI is recommended over Flask: Pydantic gives validation and `/docs` for free. Serve `frontend/` from FastAPI so no CORS setup is needed.

## 2. Phases

### 01 Problem definition and data understanding
**Problem:** flag machines at risk early enough to inspect them. Note that the data has no stated prediction horizon, so `Failure_Flag` supports "risk state of this reading", not "will fail within N days".

**Users:** operators (status and reason), maintenance engineers (probability, drivers, history of limits).

| Tier | Rule (p = calibrated probability) | Action |
|---|---|---|
| Good State | p < t_warn | Continue |
| Early Warning / Inspect | t_warn <= p < t_crit | Schedule inspection |
| Endangered / Unsafe | p >= t_crit | Escalate, follow site safety procedure |

**Success criteria (proposed targets, valid only if Gate 0 passes):**
- Test PR-AUC at least 3x the failure rate.
- Recall at t_warn at least 0.80, with precision at least 2x the failure rate.
- Brier score better than predicting the failure rate for every row.
- Single prediction with SHAP under 200 ms (p95) on your laptop.

**Column roles** (assigned from names, since the dictionary cannot confirm them):

| Role | Columns |
|---|---|
| Target | Failure_Flag |
| IDs (split only) | Machine_ID, Factory_ID |
| Outcome-derived, exclude | Failure_Type, Criticality_Level, Days_To_Failure, Remaining_Useful_Life, Predictive_Risk_Score, Sensor_Health_Score |
| Possibly known only after the event, exclude by default | Downtime_Hours, Maintenance_Cost_USD, Spare_Parts_Replaced, Maintenance_Type, Maintenance_Team, Efficiency_Score |
| Operational or calendar, exclude at first | Production_Line, Production_Count, Energy_Consumption_kWh, Battery_Backup_Status, Day_of_Week, Month, Quarter |
| Raw inputs | Temperature_C, Vibration_mm_s, Pressure_bar, Voltage_V, Current_A, Humidity_Percent, Noise_dB, RPM, Torque_Nm, Power_kW, Runtime_Hours, Utilization_Percent, Ambient_Temperature, Air_Quality_Index, Dust_Level, Machine_Type |
| Used to derive features | Timestamp, Last_Maintenance_Date, Installation_Year |

**Provenance:** record the Kaggle slug `roshaaann30/industrial-iot-predictive-maintenance-dataset`, download date, licence and file SHA-256. I could not find the Kaggle page by search, so check licence and origin yourself.

**Deliverable:** `01_data_understanding.ipynb`, data card. **Libraries:** pandas, hashlib. **Pitfall:** treating column names as proof of meaning.

### 02 Data cleaning
- Load with `keep_default_na=False, na_values=[""]`. Otherwise pandas reads the label "None" as missing.
- Use `float32`, `int32` and `category` dtypes. Save a Parquet copy (needs pyarrow).
- Audit missing values, exact duplicates, duplicate (Machine_ID, Timestamp), and near duplicates (identical sensor vectors after rounding).
- Physics rules: no negative RPM, voltage, current, vibration, pressure or runtime; percentages within 0-100; last maintenance not after Timestamp; installation year not after Timestamp.
- Consistency: cross-tabulate Failure_Flag against Failure_Type and Criticality_Level. Keep Failure_Flag as the target, report the conflict rate, and do not silently rewrite labels.
- Check whether Factory_ID, Machine_Type and Installation_Year stay fixed per machine.
- Outliers: report IQR and Z-score counts with failure rate inside and outside the fences. Keep physically possible extremes, since they may be the failures. Set impossible values to missing. Cap only for logistic regression, with limits fitted on train.

**Deliverable:** `02_cleaning.ipynb`, before/after table (rows, nulls, min, max, failure rate). **Libraries:** pandas, numpy, scipy. **Pitfall:** fitting caps or imputers on all rows.

### 03 EDA
Make the split first and explore **training rows only**. Plot a 20-30k stratified sample; compute statistics on all training rows.

- **03.A Univariate:** histograms, KDEs, boxplots, count plots.
- **03.B Bivariate:** Pearson and Spearman heatmaps, distributions by Failure_Flag, binned failure rate per sensor, GroupBy by Failure_Type and Machine_Type, mutual information.
- **03.C Multivariate:** VIF (statsmodels), pairs such as temperature x vibration and torque x RPM shown as failure-rate heatmaps, counts per failure mode (flag any under 1%).
- **03.D Insights:** at least 3, each written as *evidence -> feature decision -> modeling risk*.

Candidate findings to confirm or reject (not results yet):
1. Flag and type conflict -> binary target only -> label noise limits recall.
2. Power is inconsistent with torque x speed -> treat ratios as statistical, not physical -> weak engineered features.
3. Sensors show little relation to the flag -> report lift with confidence intervals -> model may be no better than chance.

**Deliverable:** `03_eda.ipynb`, figures in `reports/figures/`. **Libraries:** matplotlib, seaborn, statsmodels. **Pitfall:** writing findings before seeing the plots.

### 04 Preprocessing
**Split:** `StratifiedGroupKFold(10, shuffle=True, random_state=42)` grouped by Machine_ID: folds 0-1 test (20%), 2 validation, 3 calibration, 4-9 train (60%). Save the indices. As a secondary check, train on earlier timestamps and score later ones within the non-test data.

**Pipeline:** `FeatureBuilder -> ColumnTransformer -> estimator`. Median imputation with missing indicators; one-hot for Machine_Type; scaling for logistic regression only.

**Engineered features** (in `src/features.py`, used by both notebook and API):

| Feature | Formula |
|---|---|
| Thermal_Delta | Temperature_C - Ambient_Temperature |
| Mech_Power_kW | Torque_Nm x RPM x 2*pi / 60000 |
| Elec_Power_kVA | Voltage_V x Current_A / 1000 (phase type unknown) |
| Power_Residual | Power_kW - Mech_Power_kW |
| Vib_per_kRPM | Vibration_mm_s / max(RPM/1000, 0.1) |
| Machine_Age | year(Timestamp) - Installation_Year |
| Days_Since_Maint | Timestamp - Last_Maintenance_Date |
| Runtime_per_Year | Runtime_Hours / max(Machine_Age, 1) |

Rolling features: only if readings per machine form a believable time series. They must use past rows only, and the API would then need recent history as input. Leave them out of version 1.

**Ablation:** same folds and model, raw vs raw + engineered. Keep features only if the mean PR-AUC gain exceeds the fold-to-fold spread.

**Imbalance:** start with `class_weight="balanced"` or `scale_pos_weight`. If you try SMOTE, put it in an `imblearn` Pipeline so it runs inside training folds only.

**Deliverable:** `04_preprocessing.ipynb`, `src/features.py`, split indices. **Pitfall:** row-wise random split, which leaks machine identity.

### 05 Build and train
| Model | Why | Starting grid |
|---|---|---|
| Logistic regression | Interpretable baseline | C: 0.01, 0.1, 1, 10 |
| Random forest | Non-linear, bagging | n_estimators 200; max_depth 8, 14; min_samples_leaf 20, 100; max_samples 0.5 |
| LightGBM | Boosting, fast on CPU, TreeSHAP | num_leaves 15, 31, 63; learning_rate 0.02, 0.05; min_child_samples 50, 200; reg_lambda 0, 1, 5 |

- Include a `DummyClassifier` as the floor.
- Record for defaults: PR-AUC, ROC-AUC, recall, fit time, single-row latency, saved size.
- Tune with `RandomizedSearchCV` (about 20 trials, 3 group folds, `scoring="average_precision"`). Confirm the best two with 5 folds.
- Run on CPU; the GPU is not needed at this size. Avoid nested parallelism (`n_jobs=-1` in only one place).
- Select by PR-AUC. Within one standard deviation, prefer the smaller and faster model.

**Deliverable:** `05_modeling.ipynb`, benchmark table, tuning log. **Pitfall:** early stopping or tuning against validation or test.

### 06 Evaluation, errors and reliability
- Calibrate with `CalibratedClassifierCV(FrozenEstimator(pipe), method="isotonic")` on the calibration fold (scikit-learn 1.6+). Compare with `sigmoid`.
- Plot reliability curves; report Brier score.
- Choose thresholds on validation: t_warn from a recall target, t_crit from a precision target. State the assumed cost of a miss vs a false alarm.
- Score test **once**: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices, with bootstrap intervals resampled by machine.
- Compare false negatives and false positives with correct cases by Machine_Type, Factory_ID, failure mode, age and sensor ranges.

**Deliverable:** `06_evaluation.ipynb`, model card metrics. **Pitfall:** quoting accuracy; predicting "no failure" can score high on it.

### 07 Explainable AI
- `shap.TreeExplainer` on the fitted tree model, using transformed features. Global: mean |SHAP| and beeswarm on about 2,000 rows. Local: one row.
- SHAP here explains the **uncalibrated model score** (log-odds for LightGBM), not the calibrated percentage. So do not say "pushed risk +34%". Say "High vibration raised the risk score the most".
- Map one-hot columns back to their source field. Show the top 5, with templates in `reason_codes.py`. Call a value "high" only by comparing it with training percentiles.
- Limitations: not causal; correlated features share credit; dataset origin unverified; unreliable outside training ranges; check recall by Machine_Type and Factory_ID.

**Deliverable:** `07_explainability.ipynb`, `src/reason_codes.py`, model card. **Pitfall:** presenting explanations of a no-signal model as engineering insight.

### 08 Application and deployment
- Save with `joblib`; reload in a fresh process and assert identical predictions on 20 rows. Pin versions with `pip freeze`. Only load joblib files you made yourself.
- Load artifacts once at startup. If the explainer fails to load or pickle, rebuild it from the model.
- Validate with Pydantic: `extra="forbid"`, types, ranges from `schema.json`, no NaN or infinity, date order.
- Frontend: `index.html`, `styles.css`, `app.js`. Form with matching client checks, SVG gauge, tier badge (text and colour), Chart.js horizontal bars, error panel. Insert text with `textContent`.
- Presets (Healthy, Early Warning, Critical): take real validation rows that the model places in each tier. If it never produces a tier, say so rather than hand-editing values.
- Tests: pytest with FastAPI `TestClient` for valid, missing, out-of-range, wrong-type and malformed input.

**Pitfall:** re-implementing feature formulas in the API or JavaScript.

## 3. API contract

### GET /health
    200 {"status":"ok","model_loaded":true,"explainer_loaded":true,"model_version":"1.0.0"}
    503 {"status":"unavailable","model_loaded":false,"explainer_loaded":false,"model_version":null}

### POST /predict
Request (all fields required in version 1):

    {
      "machine_type": "Pump",
      "timestamp": "2025-01-17T04:12:00",
      "last_maintenance_date": "2025-01-01T04:12:00",
      "installation_year": 2015,
      "temperature_c": 61.8,
      "vibration_mm_s": 16.2,
      "pressure_bar": 13.0,
      "voltage_v": 369.5,
      "current_a": 179.4,
      "humidity_percent": 72.6,
      "noise_db": 84.3,
      "rpm": 1079,
      "torque_nm": 800.5,
      "power_kw": 288.6,
      "runtime_hours": 23755.8,
      "utilization_percent": 77.2,
      "ambient_temperature": 39.6,
      "air_quality_index": 266,
      "dust_level": 80.0
    }

Allowed machine types seen so far: CNC, Compressor, Conveyor, Lathe, Pump, Robot. Build the final list and numeric ranges from training data.

Response 200 (values are illustrative):

    {
      "failure_probability": 0.23,
      "tier": "EARLY_WARNING",
      "tier_label": "Early Warning / Inspect",
      "thresholds": {"warn": 0.15, "critical": 0.45},
      "explanation": {
        "space": "model_log_odds",
        "base_value": -2.10,
        "contributions": [
          {"feature":"vibration_mm_s","value":16.2,"shap":0.41,"direction":"raises"},
          {"feature":"temperature_c","value":61.8,"shap":-0.12,"direction":"lowers"}
        ],
        "other_features_shap": 0.05,
        "reasons": ["High vibration raised the risk score the most."]
      },
      "warnings": [],
      "model_version": "1.0.0"
    }

Errors share one shape. Use 400 for malformed JSON and 422 for schema, type, range or missing-field errors. FastAPI returns 422 for bad JSON by default, so override `RequestValidationError`.

    {"error":"validation_error",
     "details":[{"field":"rpm","message":"must be greater than or equal to 0","received":-5}]}

## 4. Repository structure

    Machine_failure_prediction/
      PLAN.md
      README.md
      requirements.txt
      .gitignore              (data/, models/*.joblib, .venv/)
      data/                   (Parquet copy, split indices)
      notebooks/              01 ... 07
      src/
        signal_check.py
        config.py  data.py  features.py  train.py  reason_codes.py
        api/ main.py  schemas.py  service.py
      models/                 model.joblib, explainer.joblib, *.json
      frontend/               index.html, styles.css, app.js
      reports/                figures/, model_card.md
      tests/                  test_features.py, test_api.py

`requirements.txt`: pandas, numpy, pyarrow, scipy, statsmodels, matplotlib, seaborn, scikit-learn>=1.6, lightgbm, shap, joblib, imbalanced-learn, fastapi, uvicorn, jupyter, pytest, httpx.

### Launch (PowerShell)
Works once the notebooks and API are written.

    cd "D:\Academic_projects\Machine Learning\Machine_failure_prediction"
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src/signal_check.py
    jupyter notebook
    uvicorn src.api.main:app --reload
    # open http://127.0.0.1:8000  (API docs at /docs)

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## 5. Milestones

- [ ] M0 Environment set up; Gate 0 run; route agreed
- [ ] M1 Problem statement and data card (01)
- [ ] M2 Cleaning audit with before/after evidence (02)
- [ ] M3 Split saved; EDA with 3 or more findings (03)
- [ ] M4 Pipeline, features, ablation (04)
- [ ] M5 Three models benchmarked and tuned (05)
- [ ] M6 Calibration, thresholds, single test run, error analysis (06)
- [ ] M7 Global and local SHAP, reason codes, limitations (07)
- [ ] M8 Artifacts reload correctly; API tests pass; UI works end to end (08)
- [ ] M9 README reproduced from a clean virtual environment
