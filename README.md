# NightShift_ML

Night-shift industrial control-room simulation where real ML models run the building. You sit from `00:00` to `06:00` keeping coolant pumps, ventilation turbines, and facility security from collapsing while every alert, remaining-life countdown, and threat signal comes from a real trained pipeline (zero scripted risk numbers).

Built one submittable Night at a time: every Night has to make it to 6 AM with passing `pytest`, offline-safe assets, and verified metrics.

---

## 1. Current Checkpoint (`v3.0`: Night 1 + Night 2 + Night 3 Live at 6 AM)

### Live in the Browser Right Now
- **Maintenance Shift Terminal (`/`):**
  - 36-tick night shift (`00:00` to `06:00`) juggling two coupled ML survival systems inside the restaurant:
    - **Coolant Pumps -> Room Temperature (`Microsoft PdM`):** 4 held-out Nov-Dec 2015 pumps on two parallel loops (`Line A`: `PUMP-A1`, `PUMP-A2`; `Line B`: `PUMP-B1`, `PUMP-B2`) from `models/pdm_replay_pool.json` (`101 KB`).
    - **Ventilation Turbines -> Oxygen (`NASA C-MAPSS FD001`):** 2 held-out unseen turbofan engines (`TURB-1`, `TURB-2`) from `models/cmapss/cmapss_replay_pool.json` (`67 KB`) driving Airflow (`ventilation_pct`), Oxygen (`oxygen_pct`, warning `<= 65%` with progressive `#hypoxia-veil`, `hypoxia_blackout <= 20%`), and Remaining Useful Life (`RUL` cycles).
  - **3D Restaurant Wireframe Pipeline Map (`frontend/map3d.js`):** Renders the real pizzeria shell (`models/fnaf_pizzaria.glb`, filtered to 22 `world_geometry_*` meshes = `8,500` tris with textures stripped) carrying continuous Coolant and Air pipelines with shared-`EdgesGeometry` wireframes of the real Pump (`simple_centrifugal_pump_model.glb`) and Turbine (`turbine_dynamo.glb`) GLBs mounted inline. Flagged machines ping on the map without auto-popping.
  - **Camera Zoom-In + Classic Dark-Blue CAD Blueprint:** Clicking any wireframe machine, callout pin, or left-rail alert smoothly zooms the 3D camera onto that unit and opens the dark-blue drafting-grid blueprint inspector (`#072052`, 24px/96px square grid) showing specs, failure docs, SHAP drivers, normal-band sparklines, and **only that single machine's GLB**, disposed on close to protect 4 GB GPU VRAM.
  - **Replace / Overhaul vs. Glowing Pipeline Reroute:**
    - **Timed Replace (Pumps) & Timed Overhaul (Turbines):** Takes the unit offline (`4`/`6` ticks for pumps at `$400`/`$1,500`; `5`/`7` ticks for turbines at `$600`/`$2,000`). Lower cooling or airflow pushes Room Temp toward `60 C` or Oxygen toward `20%` unless you throttle operations (`100%`, `60%`, `25% Lay Down`) or reroute. Fixing the right pump component or overhauling a turbine splices onto a real healthy baseline (`counterfactual_branched = True`), drops risk / restores RUL, and tracks ghost baseline savings. Swapping the wrong pump part logs `wrong_part` and leaves the fault climbing.
    - **Contextual Coolant & Air Reroutes:** Tucked inside **Reroute Pipeline** until opened. Diverting Coolant (`Line A`/`B`) or Air (`Duct A`/`B`) lights up the rerouted 3D pipeline with glowing flow beads while doubling load (`2.0x`) and feeding real physical strain / accelerated wear straight into the backup machine's live LightGBM model.
  - **Diagnostic Hold & Fault Injection:** Pause the shift clock on demand to inspect SHAP, counterfactual baselines, or inject pump/turbine faults cleanly.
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

See `reports/model_card.md` for full error slices, calibration choices, ablation numbers, and limitations for both models.

---

## 3. External Verification Logs (`data/logs/`)

Runtime logs stay outside the browser so every claim can be audited in pandas or Excel:
- `inference_log.csv`: every `/predict` call (probability, tier, top SHAP driver, top component, latency, warnings).
- `maintenance_events.csv`: every replace, overhaul, wrong-part swap, breakdown/stall, and pipeline reroute (`risk_before`, `risk_after`, `backup_load_mult`, `cost_delta`, `baseline_failure_tick`, `net_saved`).
- `shift_telemetry.csv`: per-tick `room_temp_c`, `cooling_pct`, `throttle_pct`, `production_score`, pump counts, reroute line, `oxygen_pct`, and `turbines_online`.
- `shift_summaries.jsonl`: one JSON record per finished shift (6 AM survival or cause of failure, prevented breakdowns/stalls, false alarms, wrong-part swaps, actual vs. baseline cost, net saved).

---

## 4. Repository Layout

```text
NightShift_ML/
  data/
    pdm/                 5 Microsoft PdM CSVs (gitignored)
    cmapss/              NASA C-MAPSS FD001-FD004 CSVs (gitignored)
    esc50/               ESC-50 archive (gitignored, queued for Night 4)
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
    sim_engine.py        PlantSimulator (Room Temp, Oxygen, reroutes, counterfactuals)
    reason_codes.py      Groups PdM SHAP log-odds into operator messages
    app.py               FastAPI server (/, /lab, /predict, /sim/*, /cmapss/schema, GLBs)
  frontend/
    shift.html, shift.css, shift.js, map3d.js   Maintenance Shift Terminal + 3D map/CAD (/)
    index.html, styles.css, app.js              Manual Single-Machine Lab (/lab)
    assets/manifest.json                        GLB manifest (zero code-generated 3D models)
    vendor/                                     Local Three.js r128 + GLTFLoader (100% offline)
  models/                Exported PdM + C-MAPSS joblib models, replay pools, GLB assets
  reports/               CSVs, figures/, model_card.md
  tests/                 test_features.py, test_api.py, test_sim.py, test_cmapss.py (41 passing)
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

# 3. Run automated checks (41/41 passing)
.venv\Scripts\python.exe -m pytest -v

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
| **Night 4 (`v4.0`)** | Security Office + FNaF CCTV cameras + animatronics + `ESC-50` audio threat scanner / live mic | Queued |
| **Night 5 (`v5.0`)** | Webcam emotion director (`RAF-DB` MobileNetV2 trained on Colab, CPU inference locally) | Queued |
| **Night 6 (`v6.0`)** | Custom Night stretch: tabular player-action predictor trained on `data/logs/player_sessions.csv` | Stretch |
