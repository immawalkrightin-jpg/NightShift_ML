# NightShift_ML

Night-shift industrial control-room simulation where real ML models run the building. You sit from `00:00` to `06:00` keeping coolant pumps, ventilation turbines, and facility security from collapsing while every alert, remaining-life countdown, and threat signal comes from a real trained pipeline (zero scripted risk numbers).

Built one submittable Night at a time: every Night has to make it to 6 AM with passing `pytest`, offline-safe assets, and verified metrics.

---

## 1. Current Checkpoint (`v4.0`: Night 1 + Night 2 + Night 3 + Night 4 Live at 6 AM)

### Live in the Browser Right Now
- **Three-Mode First-Person Control Room (`/`):**
  - **1: First-Person Security Office (Default Landing View, `frontend/security3d.js`):** Full-viewport zero-scroll view (`100vw x 100vh`) seated behind the real rear guard desk (`Object_414`) inside `models/fnaf_ucn_map.glb` (`61.5K` tris) with two dark matte clickable desk monitors (**Left: Security CCTV**, **Right: Diagnostic Terminal**), classic FNaF top-right clock (`12 AM` to `6 AM`), minimal bottom-left vitals & power usage bars, `[H]` controls/shift menu, smooth mouse-drag / `A`/`D` pan, and **4 real built-in animatable office doors & vents** (`door2_90` Left Door `[Q]`, `door1_91` Right Door `[E]`, `vent_door1_92` Front Overhead Vent + `vent_door2_89` Side Floor Vent `[V]`) draining building Power (`power_pct`).
  - **2: Security CCTV + Audio Threat ML (`ESC-50`, `frontend/security.js`):** 13 classic monochrome UCN cameras split cleanly across **`[FACILITY (8)]`** (`CAM_01` Left Hall, `CAM_02` Right Hall, `CAM_03` Show Stage, `CAM_04` Kitchen Audio-Only, `CAM_05` Main Hall, `CAM_06` Backroom, `CAM_07` Prize Corner, `CAM_08` Parts & East) and **`[VENTS (5)]`** (`VENT_01` Office Vent looking up the ramp, `VENT_02` West Trunk, `VENT_03` South Vent, `VENT_04` Mid-East Vent, `VENT_05` Side Floor Duct; `[Tab]` toggles layers). Tracks **4 animated FNaF AR animatronics** calibrated to matching `1.62 m` eye height (`Freddy Fazbear` & `Bonnie` starting together on `CAM_03` Show Stage, floor-only; `Lefty` starting `deactivated` in `CAM_06` Backroom with reversed-`Shutdown` mechanical wake-up & hybrid floor/vent routing; `Mangle` starting in `CAM_06` Backroom as a vent-only stalker) running a real-time **Walk -> Stop & Observe -> Decide** state machine. Includes the **Hallway Audio Scanner** (live CPU PyTorch 2D Mel-CNN inference on strictly unseen Fold-5 `ESC-50` WAVs with real `<audio>` playback + grayscale `32x48` Mel-spectrogram) and opt-in **Live Mic ("Don't Make a Sound")** WebAudio PCM recorder.
  - **3: Diagnostic / Maintenance Terminal (`frontend/map3d.js`, `frontend/shift.js`):** Full 3D wireframe of `fnaf_ucn_map.glb` carrying Coolant pipelines down the Left/Right Corridors and Air Ducts through the real Center Overhead Vent, with inline real Pump (`Microsoft PdM`, Room Temp) and Turbine (`NASA C-MAPSS FD001`, Oxygen + hypoxia veil) wireframes, smooth camera zoom-in, classic dark-blue square-grid CAD blueprint inspector, timed Replace/Overhaul, glowing `2.0x` Pipeline Reroute strain, counterfactual baselines, and Diagnostic Hold.
  - **VRAM Discipline (`4 GB Quadro M2000M`):** Only 1 WebGL scene renders at a time (Office/CCTV pauses Terminal; Terminal pauses Office/CCTV; Blueprint disposes on close). All 3 ML pipelines run on CPU (`0 MB` GPU VRAM).
- **Manual Single-Machine Lab (`/lab`):** Standalone PdM diagnostic page with Sep-Oct recorded presets, CSV editing, synthetic fault generator, live ramp, and 3D pump inspection.

### Gate 0 Pivot Note (`archive_250k/`)
The first 250k-row CSV failed Gate 0 (`archive_250k/signal_check_250k.py`): real labels scored no better than shuffled labels, `Failure_Flag` disagreed with `Failure_Type`, and `Power_kW` broke physics. We kept that folder as proof of why we pivoted to the 5-table Microsoft PdM dataset (`data/pdm/`) and added NASA C-MAPSS (`data/cmapss/`).

---

## 2. Verified ML Results

### Model 1: Coolant Pumps (`Microsoft PdM`, Binary Classification, Nov-Dec 2015 Holdout)
Chronological split with a 24h boundary gap between every slice: Train (Jan-Aug), Calibration (Sep), Validation (Oct), Test (Nov-Dec). Simulated 5-table telemetry (100 machines, 1 year, 761 failures); scores reflect clean simulated precursors, not real plant reliability.

| Metric | Test @ Warn (`0.20`) | Test @ Critical (`0.80`) |
|---|---|---|
| PR-AUC | `0.9985` (95% CI `0.9965` to `0.9998`) | `0.9985` |
| ROC-AUC | `1.0000` (`0.99997`) | `1.0000` |
| Row Precision / Recall / F1 | `0.9878` / `0.9955` / `0.9916` | `0.9920` / `0.9754` / `0.9836` |
| Brier Score | `0.0004` (constant-rate floor `0.0177`) | `0.0004` |
| Event Recall (111 test failures) | `1.000` (0 missed events, `24.0 h` median lead) | - |
| False Alert Episodes / Machine-Month | `0.0152` (3 false episodes total) | - |

Calibrated per-component test PR-AUC (`models/components.joblib`): `comp1` `0.9762`, `comp2` `1.0000`, `comp3` `1.0000`, `comp4` `0.9994`.

### Model 2: Ventilation Turbines (`NASA C-MAPSS FD001`, RUL Regression, 100 Unseen Test Engines)
Engine-grouped 5-fold `GroupKFold` CV on `train_FD001.csv` (`73` strictly causal per-engine rolling features, piecewise RUL cap `125`), evaluated once on official `test_FD001.csv` + `RUL_FD001.csv`.

| Model (5-fold Engine `GroupKFold`) | CV RMSE | CV MAE | Fit Time |
|---|---|---|---|
| Dummy (mean floor) | `41.67` | `36.97` | `0.07 s` |
| Ridge | `18.00` | `14.52` | `0.21 s` |
| Random Forest | `15.44` | `10.38` | `87.73 s` |
| **LightGBM (tuned)** | **`14.66`** | **`10.18`** | **`4.15 s`** |

- **Official `test_FD001`:** RMSE **`16.30`** cycles (95% CI `13.94` to `18.80`; `15.17` capped), MAE **`12.23`** cycles (95% CI `10.26` to `14.67`), R² **`0.846`**, NASA PHM08 asymmetric score **`450.0`**, predict + SHAP p95 latency **`6.79 ms`** on CPU (`0 MB` GPU VRAM).

### Model 3: Security Acoustic Threat Classifier (`ESC-50`, 20-Class / 3-Group Audio ML, Fold-5 Holdout)
Official ESC-50 folds (`800` clips across 20 security-relevant classes, zero `src_file` overlap): 4-fold CV on Folds 1-4 (`640` clips), tested once on unseen Fold 5 (`160` clips).

| Model (Official 4-Fold CV, Folds 1-4) | CV Macro-F1 | CV Accuracy | CV Threat PR-AUC | Fit Time |
|---|---:|---:|---:|---:|
| Dummy | `0.222` | `0.500` | `0.500` | `0.02 s` |
| SVM (RBF, 92 MFCC/spectral) | `0.686` | `0.728` | `0.900` | `0.47 s` |
| LightGBM (92 MFCC/spectral) | `0.688` | `0.728` | `0.927` | `4.51 s` |
| Random Forest (92 MFCC/spectral) | `0.692` | `0.727` | `0.920` | `1.68 s` |
| **PyTorch 2D Mel-CNN (`23.7K` params)** | **`0.736`** | **`0.770`** | **`0.943`** | `212.5 s` |

- **Strictly Unseen Fold 5 (`160` clips):** `PyTorch_MelCNN` (`101 KB` `.pt`) Threat PR-AUC **`0.954`** (95% CI `0.920` to `0.979`), Macro-F1 `0.669`, Accuracy `0.725`; `RandomForest` (MFCC) Threat PR-AUC `0.922`, Macro-F1 `0.747`, Accuracy `0.769`; 20-class `SVC` cue tagger Accuracy `0.569` (11.4x lift); CPU p95 latency **`91.6 ms`** (`0 MB` GPU VRAM).

See `reports/model_card.md` for full error slices, calibration choices, ablation numbers, and limitations for all three models.

---

## 3. External Verification Logs (`data/logs/`)

Runtime logs stay outside the browser so every claim can be audited in pandas or Excel:
- `inference_log.csv`: every `/predict` call (probability, tier, top SHAP driver, top component, latency, warnings).
- `maintenance_events.csv`: every replace, overhaul, wrong-part swap, breakdown/stall, and pipeline reroute (`risk_before`, `risk_after`, `backup_load_mult`, `cost_delta`, `baseline_failure_tick`, `net_saved`).
- `shift_telemetry.csv`: per-tick `room_temp_c`, `cooling_pct`, `throttle_pct`, `production_score`, pump counts, reroute line, `oxygen_pct`, `turbines_online`, and `power_pct`.
- `security_incidents.csv`: every camera audio scan, live-mic lure, door block, animatronic advance, and breach (`ml_group`, `ml_cue`, `threat_prob`, `door_closed`, `power_pct`).
- `player_sessions.csv`: per-tick & per-action shift state snapshots (`power_pct`, `room_temp_c`, `oxygen_pct`, `active_view`, `active_cam`, doors, all 4 animatronic locations, flagged machines, `player_action`) collected for Night 6 Custom Night training.
- `shift_summaries.jsonl`: one JSON record per finished shift (6 AM survival or cause of failure, prevented breakdowns/stalls, door blocks, min power/oxygen, actual vs. baseline cost, net saved).

---

## 4. Repository Layout

```text
NightShift_ML/
  data/
    pdm/                 5 Microsoft PdM CSVs (gitignored)
    cmapss/              NASA C-MAPSS FD001-FD004 CSVs (gitignored)
    esc50/               ESC-50 archive (gitignored, 2,000 clips)
    logs/                Runtime CSV/JSONL audit logs (gitignored)
  notebooks/
    machine_failure_early_warning.ipynb
  src/
    features.py          Causal PdM feature builder (train + API + sim)
    signal_check.py      Gate 0 real-vs-shuffled signal test
    train_components.py  Calibrated PdM component models (comp1-comp4)
    make_presets.py      Sep-Oct example windows for /lab
    build_replay_pool.py Extracts 4 held-out Nov-Dec PdM pump episodes
    cmapss_features.py   Causal C-MAPSS feature builder + NASA score + SHAP narration
    train_cmapss.py      C-MAPSS FD001 benchmark, tuning, figures & replay pool export
    turbine_sim.py       Ventilation turbine + Oxygen subsystem (TURB-1, TURB-2)
    audio_features.py    ESC-50 92 MFCC/spectral + log-Mel + SmallMelCNN (PyTorch)
    train_audio.py       ESC-50 5-model official-fold benchmark + Fold-5 replay pool
    security_sim.py      UCN cameras, 4 animatronics, 3 doors/vents, audio scanner & logs
    sim_engine.py        PlantSimulator (Room Temp, Oxygen, Security, counterfactuals)
    reason_codes.py      Groups PdM SHAP log-odds into operator messages
    app.py               FastAPI server (/, /lab, /predict, /predict/audio, /sim/*, GLBs)
  frontend/
    shift.html, shift.css, shift.js, map3d.js, security3d.js, security.js   3-View Control Room (/)
    index.html, styles.css, app.js                                          Manual Lab (/lab)
    assets/manifest.json                                                    7 real GLB assets
    vendor/                                                                 Local Three.js r128
  models/                Exported PdM + C-MAPSS + Audio models, Fold-5 WAVs, 7 GLB assets
  reports/               CSVs, figures/, model_card.md
  tests/                 test_features.py, test_api.py, test_sim.py, test_cmapss.py, test_audio.py (53 passing)
  archive_250k/          Failed first dataset Gate 0 evidence
```

---

## 5. Setup, Reproduce & Launch (Windows PowerShell)

```powershell
# 1. Install dependencies
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Optional: rebuild PdM + C-MAPSS artifacts (requires data/pdm and data/cmapss)
.venv\Scripts\python.exe src\signal_check.py
Set-Location notebooks
..\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace machine_failure_early_warning.ipynb
Set-Location ..
.venv\Scripts\python.exe src\train_components.py
.venv\Scripts\python.exe src\make_presets.py
.venv\Scripts\python.exe src\build_replay_pool.py
.venv\Scripts\python.exe src\train_cmapss.py
.venv\Scripts\python.exe src\train_audio.py

# 3. Run automated checks (53/53 passing)
.venv\Scripts\python.exe -m pytest tests -v

# 4. Launch locally (works 100% offline)
.venv\Scripts\python.exe -m uvicorn app:app --app-dir src --host 127.0.0.1 --port 8000
```

- **Maintenance Shift Terminal:** `http://127.0.0.1:8000/`
- **Manual Single-Machine Lab:** `http://127.0.0.1:8000/lab`

---

## 6. Six-Night Roadmap

| Night | Scope | 6 AM Status |
|---|---|---|
| **Night 1 (`v1.0`)** | Clean PdM pipeline, calibrated `comp1`-`comp4`, offline SCADA `/lab`, leakage & parity tests, `inference_log.csv` | **Done (22/22 green)** |
| **Night 2 (`v2.0`)** | 3D wireframe coolant map, on-demand CAD blueprint inspector, timed Replace vs. Pipeline Reroute 2x strain, Room Temp, counterfactual logs | **Done (32/32 green)** |
| **Night 3 (`v3.0`)** | NASA C-MAPSS `FD001` RUL regression + Oxygen + full `fnaf_pizzaria.glb` wireframe pipeline map (inline Pump/Turbine wireframes, camera zoom-in, glowing reroute, dark-blue CAD grid) | **Done (41/41 green)** |
| **Night 4 (`v4.0`)** | Zero-scroll First-Person UCN Office (`fnaf_ucn_map.glb`, real rear guard desk, 4 sliding doors/vents), 13 UCN CCTV cams (`8` Facility + `5` Real Vents) + 4 calibrated FNaF AR rigs (Walk/Observe/Decide + Lefty wake-up) + `ESC-50` PyTorch Mel-CNN Audio Scanner & Live Mic | **Done (53/53 green)** |
| **Night 5 (`v5.0`)** | Webcam emotion director (`RAF-DB` MobileNetV2 trained on Colab, CPU inference locally) | Queued |
| **Night 6 (`v6.0`)** | Custom Night stretch: tabular player-action predictor trained on `data/logs/player_sessions.csv` | Stretch |
