# NightShift_ML

Night-shift industrial control-room simulation where real ML models run the building. You sit from `00:00` to `06:00` keeping coolant pumps, ventilation turbines, and facility security from collapsing while every alert, remaining-life countdown, and threat signal comes from a real trained pipeline (zero scripted risk numbers).

Built one submittable Night at a time: every Night has to make it to 6 AM with passing `pytest`, offline-safe assets, and verified metrics.

---

## 1. Current Checkpoint (`v6.0`: Player Habit Online Adaptation, OG 6 AM Ending, 3 Horror Themes, Webcam Emotion Vision, RL Planning Brains & Trimesh Routing)

### Live in the Browser Right Now
- **Three-Mode First-Person Control Room (`/`):**
  - **0: Classic VHS Loading & Live 3D FNaF Title Screen (`frontend/security3d.js`, `frontend/shift.html`, `frontend/shift.css`):** Opens on a pure-black pixelated VHS **`Loading...`** screen locking input and audio until all 7 GLBs finish downloading, then fades into an iconic FNaF-style **live 3D VHS Title Screen** with animated horizontal tracking bar and scanline flicker (Freddy Fazbear looming chest-up in pitch darkness on the right half of the frame with in-frame FNaF 1 head-twitch VHS glitches to Bonnie and Chica behind a transparent left-aligned `New Game` / `Continue < Night 1-4 >` / `Options` / `Manual Lab` menu with `>>` hover cursor; Controls live tucked inside `Options -> Controls`, and surviving 6 AM automatically unlocks and advances to the next night via `Proceed to Night X`).
  - **1: First-Person Security Office (`frontend/security3d.js`, `frontend/audio_fx.js`):** Full-viewport zero-scroll horror view (`100vw x 100vh`) seated behind the real rear guard desk (`Object_414`) inside `models/fnaf_ucn_map.glb` (`61.5K` tris, invisible Source-engine trigger plane hidden) with pitch-dark lighting (133 self-lit map emissives clamped to `0.05`), exponential fog, **5 live-switchable WebGL horror shaders** (`[G]` or `Options -> Shader`: `VHS 1993`, `EYE FOCUS`, `NIGHT VISION`, `BLOOD NOIR`, `CRT CLEAN`), ACES filmic tone mapping, close-up **face-only dynamic head-bone jumpscares** (`0.64 m` from live jaws on a pure `#000000` void with overhead strobe), flickering warm tungsten desk light, two dark matte clickable desk monitors (**Left: Security CCTV**, **Right: Diagnostic Terminal**), classic FNaF top-right clock (`12 AM` to `6 AM`), minimal bottom-left vitals & power usage bars, opt-in **`[C]` Webcam Emotion Vision** (`MobileNetV2` trained on `RAF-DB`, feeding live EMA facial fear/calm pressure straight into Nightmare Foxy), offline pre-baked **1993 Fazbear Industrial Training Cassettes** (`en-US-ChristopherNeural` with mechanical cassette insert clunk, `0.42 Hz` analog tape warble, and 4th-order `330-2400 Hz` landline/cassette DSP) interrupted on Night 4 by a real-time **tape-snap screech, two-tone facility breach klaxon, and cold automated PA override** (`en-US-AndrewNeural`) synced to Nightmare Foxy's live sprint, distinct studio-DSP horror SFX WAVs (pneumatic blast doors, stereo hollow-steel Foxy door pounding + screen shake, knuckle knocks, multi-layered robotic jumpscare shriek), procedural WebAudio horror OST + animation-synced stereo footsteps (`[M]` mute), `[H]` minimal transparent pause/options menu, smooth mouse-drag / `A`/`D` pan, and **4 real built-in animatable office doors & vents** (`door2_90` Left Door `[Q]`, `door1_91` Right Door `[E]`, `vent_door1_92` Front Overhead Vent + `vent_door2_89` Side Floor Vent `[V]`) with rebalanced battery drain and closed-door occlusion.
  - **2: Security CCTV + Audio Threat ML (`ESC-50`, `frontend/security.js`):** 13 classic monochrome UCN cameras with tight directional flashlight lighting split cleanly across **`[FACILITY (8)]`** (`CAM_01` Left Hall, `CAM_02` Right Hall, `CAM_03` Show Stage, `CAM_04` Kitchen Audio-Only, `CAM_05` Pirate Cove & Hall, `CAM_06` Backroom, `CAM_07` Prize Corner, `CAM_08` Parts & East) and **`[VENTS (5)]`** (`VENT_01` Office Vent looking up the ramp, `VENT_02` West Trunk, `VENT_03` South Vent, `VENT_04` Mid-East Vent, `VENT_05` Side Floor Duct; `[Tab]` toggles layers). Includes a contextual defense button (**Sonic Pulse** repel on floor cams, **Movable Vent Snare** on `VNT 02`-`04`), tracks **6 animated FNaF animatronics** with textured irises + tiny haunted eye pinpricks, eerie statue-still camera head stare (`0.62 rad`), room-occupancy + XZ anti-overlap separation, staggered patrol dwell timers, continuous off-camera polyline tracking (zero camera respawning or diagonal wall shortcuts), pulled-back `1.47 m` door positions (staying visible on `CAM_01` and `CAM_02` while knocking), and exact **58,117-triangle solid-wall trimesh A* routes** (`0` wall hits across 14,209 wall segments) across Night 1-4 escalation: Night 1 `Freddy Fazbear` & `Bonnie` on `CAM_03` Show Stage; Night 2 `Chica` joining Show Stage & sabotaging coolant heat (`+1.0 C/tick`) from `CAM_04` Audio-Only Kitchen; Night 3 `Lefty` (starts `deactivated` beside the Puppet box in `CAM_07` Prize Corner, reversed-`Shutdown` wake-up, single glowing amber eye, hybrid floor/vent) & `Mangle` (`CAM_06` Backroom vent-only); Night 4 `Nightmare Foxy` (`CAM_05` Pirate Cove dual-door learning sprinter: sprints continuously down hallways at `>= 2.15 m/s` synced to Phone Guy's Night 4 panic call, zero door cooldown on open doors, alternates/targets open Left or Right doors after Slam 1, `-2%` power slam drain). Includes the **Hallway Audio Scanner** (live CPU PyTorch 2D Mel-CNN inference on strictly unseen Fold-5 `ESC-50` WAVs with real `<audio>` playback + grayscale `32x48` Mel-spectrogram) and opt-in **Live Mic ("Don't Make a Sound")** WebAudio PCM recorder.
  - **3: Diagnostic / Maintenance Terminal (`frontend/map3d.js`, `frontend/shift.js`):** Full 3D wireframe of `fnaf_ucn_map.glb` carrying Coolant pipelines down the Left/Right Corridors and Air Ducts through the real Center Overhead Vent, with inline real Pump (`Microsoft PdM`, Room Temp) and Turbine (`NASA C-MAPSS FD001`, Oxygen + hypoxia veil) wireframes, smooth camera zoom-in, classic dark-blue square-grid CAD blueprint inspector, timed Replace/Overhaul, glowing `2.0x` Pipeline Reroute strain, counterfactual baselines, and Diagnostic Hold.
  - **VRAM Discipline (`4 GB Quadro M2000M`):** Only 1 WebGL scene renders at a time (Office/CCTV pauses Terminal; Terminal pauses Office/CCTV; Blueprint disposes on close). All 6 ML pipelines (PdM, C-MAPSS, Audio CNN, RL DQN, Emotion MobileNetV2, Player Habit Online SGD) run on CPU (`0 MB` GPU VRAM).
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

### Model 4: Animatronic Planning Brains (`v4.5`, CPU PyTorch Dueling Double-DQN)
14-feature observation encoder (`src/rl_policy.py`) + 5-action masked Dueling Double-DQN (`~5.4K` params, `~43 KB` `.pt` per agent, CPU p95 latency **`0.343 ms`**, **`0 MB`** VRAM) trained for 1,200 episodes each in `NightShiftRLEnv` across 4 simulated guard archetypes (`balanced_guard`, `door_camper`, `cam_watcher`, `snare_specialist`), checkpoint-selected on 100 validation seeds (`5000..5099`), and benchmarked on **200 strictly held-out paired guard seeds (`9000..9199`)**:

| Animatronic | Random Win / Reward | v4.4 Heuristic Win / Reward | **v4.5 Double-DQN Win / Reward (95% CI)** | Learned Specialty |
|---|---|---|---|---|
| **Freddy Fazbear (`UNIT-01`)** | `17.5%` / `12.70` | `33.0%` / `18.62` | **`33.5%` / `18.06`** (`17.52` to `18.66`) | Power- & door-aware battery-drain feints (`84%` vs balanced guard) |
| **Lefty (`UNIT-03`)** | `26.0%` / `12.37` | `40.0%` / `14.22` | **`38.5%` / `18.56`** (`17.91` to `19.27`, **+4.34** reward) | Hybrid Floor vs. Vent routing avoiding snares (`94%` vs balanced guard) |
| **Mangle (`UNIT-04`)** | `42.5%` / `13.99` | `50.0%` / `15.37` | **`65.0%` / `20.97`** (`20.39` to `21.53`, **+15.0% win, +5.60** reward) | Anticipatory snare evasion into Side Floor Duct (`96%` vs snare specialist) |

Live inference runs directly inside `SecuritySubsystem._decide_action()` (exposing per-unit `policy_source` and legal `q_values` in `/sim/state`, `GET /rl/schema`, and live toggle `POST /sim/security/rl`). Full training curves, comparison bars, and Q-value strategy heatmaps are saved in `reports/figures/rl_*.png` and `notebooks/rl_animatronic_planner.ipynb`.

### Model 5: Webcam Emotion Vision (`v5.0`, `RAF-DB` + Two-Stage `MobileNetV2`)
Trained on Colab T4 GPU (`notebooks/emotion_vision_cnn.ipynb`) using the official `RAF-DB` (`shuvoalok/raf-db-dataset`) 7-emotion split (`10,430` train / `1,841` stratified val / `3,068` strictly held-out official test) with inverse-sqrt class weighting, label smoothing, two-stage ImageNet1K_V2 fine-tuning, and validation Temperature Scaling (`T = 0.9215`), exported as a self-contained **TorchScript CPU model** (`models/emotion/emotion_cnn.pt`, `9.52 MB`, local CPU p50 **`28.5 ms`** / p95 **`35.5 ms`**, **`0 MB`** GPU VRAM):

| Metric | Frozen Backbone (Val) | **Fine-Tuned MobileNetV2 (Official Test, `n=3,068`)** |
|---|---|---|
| Top-1 Accuracy | `44.49%` | **`80.74%`** (`95% CI: 79.29% to 82.02%`) |
| Macro-F1 (7 classes) | `0.3413` | **`0.7145`** (`95% CI: 0.6885 to 0.7353`) |
| Expected Calibration Error (ECE) | `0.0378` (raw test) | **`0.0251`** (temp-scaled `T = 0.9215`) |
| Key Per-Class F1 | Surprise `79.1%`, Happy `91.7%`, Neutral `78.6%` | Sad `74.4%`, Angry `73.4%`, Disgust `52.7%`, Fear `50.3%` (`72%` combined Fear/Surprise panic recall) |

Served via `src/emotion_vision.py`, `GET /emotion/schema`, `POST /predict/emotion`, and opt-in browser webcam (`[C]` / Options) streaming compressed 224x224 JPEG frames every `2.0 s` to `POST /sim/security/emotion` (EMA-smoothed live pressure modifier driving Nightmare Foxy). Diagnostic plots are saved in `reports/figures/emotion_*.png`.

### Model 6: Player Habit Predictor & Online Adaptation (`v6.0`, Bonnie Blind-Spot Flanking)
Trained on `3,198` real logged playtest rows from `data/logs/player_sessions.csv` collapsed into `1,175` strictly causal `tick -> tick + 1` transitions across `48` shifts (`23` observable + 6-tick trailing rolling features, 5-fold shift-grouped `GroupKFold` with zero same-shift leakage, `src/train_habit.py` & `notebooks/player_habit_predictor.ipynb`):

| Model (5-Fold Shift `GroupKFold`) | Accuracy | Macro-F1 | LogLoss | Blind-Spot ROC-AUC | Live `partial_fit` |
|---|---|---|---|---|---|
| `DummyMajority` | `0.663` | `0.266` | `4.656` | `0.500` | No |
| **`SGD_Online` (`alpha=0.025`, deployed)** | **`0.853`** | **`0.791`** | **`0.397`** | **`0.938`** | **Yes** |
| `LogReg_L2` | `0.857` | `0.802` | `0.388` | `0.940` | No |
| `RandomForest` | `0.857` | `0.798` | `0.386` | `0.939` | No |
| `LightGBM` | `0.847` | `0.782` | `0.421` | `0.933` | No |

Paired with a Right-Hall binary blind-spot head (`SGD_Right`: **`87.1%`** Acc, **`0.933`** ROC-AUC; CPU inference `p50 = 0.556 ms`, `p95 = 0.956 ms`, `0 MB` VRAM). Live per-shift `SGDClassifier.partial_fit()` (`eta0 = 0.05`) adapts to the active player mid-shift (`0.414 -> 0.412` prequential holdout log-loss; `0.027 -> 0.747` on a 24-step mid-shift playstyle switch vs frozen `0.027` static), driving Bonnie (`UNIT-02`) to **ambush** (`1.60x` surge when `terminal_distracted`), **flank Right** (`CAM_08 -> CAM_02 -> RIGHT_DOOR` when Left is camped and Right is exposed), or **stalk-hold** in shadow. Exposed via `GET /habit/schema` and `POST /sim/security/habit`. Figures saved in `reports/figures/habit_*.png`.

See `reports/model_card.md` for full error slices, calibration choices, ablation numbers, and limitations.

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
    rl_animatronic_planner.ipynb
    emotion_vision_cnn.ipynb
    player_habit_predictor.ipynb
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
    rl_policy.py         Shared 14-feature RL obs encoder, action mask & CPU Dueling DQN bank
    rl_env.py            Headless NightShiftRLEnv with 4 simulated night-guard archetypes
    train_rl.py          CPU Double-DQN trainer, 200-seed paired evaluator & Q-value strategy maps
    emotion_vision.py    CPU TorchScript MobileNetV2 facial emotion classifier (RAF-DB, 7 classes)
    player_habit.py      Causal 23-feature player habit tracker & live online SGDClassifier (partial_fit)
    train_habit.py       Shift-grouped 5-model habit benchmark, prequential online eval & figures
    security_sim.py      UCN cameras, 6 animatronics, 3 doors/vents, audio scanner, RL, habit flanking & logs
    build_voice_assets.py 1993 Fazbear Training Cassette (.mp3), 6 AM grandfather clock & horror SFX (.wav) builder
    sim_engine.py        PlantSimulator (Room Temp, Oxygen, Security, counterfactuals)
    reason_codes.py      Groups PdM SHAP log-odds into operator messages
    app.py               FastAPI server (/, /lab, /predict, /predict/audio, /predict/emotion, /rl/schema, /habit/schema, /sim/*, GLBs)
    launcher.py          Double-click standalone launcher (auto-port 8000-8010, auto-opens browser, writes logs beside EXE)
  NightShift_ML.spec     PyInstaller --onedir build spec for dist/NightShift_ML/NightShift_ML.exe
  frontend/
    shift.html, shift.css, shift.js, map3d.js, audio_fx.js, security3d.js, security.js   3-View Control Room (/)
    index.html, styles.css, app.js                                          Manual Lab (/lab)
    assets/manifest.json & assets/voice/                                    9 real GLBs + 28 offline audio clips
    vendor/                                                                 Local Three.js r128
  models/                Exported PdM + C-MAPSS + Audio + RL + Emotion + Habit models, Fold-5 WAVs, 9 GLB assets
  reports/               CSVs, figures/, model_card.md
  tests/                 test_features.py, test_api.py, test_sim.py, test_cmapss.py, test_audio.py, test_rl.py, test_emotion.py, test_habit.py (76 passing)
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
.venv\Scripts\python.exe src\train_rl.py
.venv\Scripts\python.exe src\train_habit.py

# 3. Run automated checks (76/76 passing)
.venv\Scripts\python.exe -m pytest tests -v

# 4. Launch locally (works 100% offline)
.venv\Scripts\python.exe -m uvicorn app:app --app-dir src --host 127.0.0.1 --port 8000

# 5. Build or launch standalone Windows executable (no Python required to run)
.venv\Scripts\pyinstaller.exe --noconfirm --clean NightShift_ML.spec
dist\NightShift_ML\NightShift_ML.exe
```

- **Standalone Windows Bundle:** Double-click `dist\NightShift_ML\NightShift_ML.exe` (packs all 6 CPU ML models, 9 GLBs, and offline voice/SFX assets into a self-contained folder; opens your browser automatically and writes runtime audit CSVs into `dist\NightShift_ML\logs\`).
- **Maintenance Shift Terminal:** `http://127.0.0.1:8000/`
- **Manual Single-Machine Lab:** `http://127.0.0.1:8000/lab`

---

## 6. Six-Night Roadmap

| Night | Scope | 6 AM Status |
|---|---|---|
| **Night 1 (`v1.0`)** | Clean PdM pipeline, calibrated `comp1`-`comp4`, offline SCADA `/lab`, leakage & parity tests, `inference_log.csv` | **Done (22/22 green)** |
| **Night 2 (`v2.0`)** | 3D wireframe coolant map, on-demand CAD blueprint inspector, timed Replace vs. Pipeline Reroute 2x strain, Room Temp, counterfactual logs | **Done (32/32 green)** |
| **Night 3 (`v3.0`)** | NASA C-MAPSS `FD001` RUL regression + Oxygen + full `fnaf_pizzaria.glb` wireframe pipeline map (inline Pump/Turbine wireframes, camera zoom-in, glowing reroute, dark-blue CAD grid) | **Done (41/41 green)** |
| **Night 4 (`v4.0`)** | Zero-scroll First-Person UCN Office (horror lighting/fog, rear guard desk, 4 sliding doors/vents), 13 UCN CCTV cams (`8` Facility + `5` Real Vents), Vent Snare & Sonic Pulse, Night 1-4 Escalation + Phone Guy calls (with interactive Night 4 Foxy panic), procedural WebAudio OST + synced footsteps, 90-degree polyline walking + `ESC-50` PyTorch Mel-CNN Audio Scanner & Live Mic | **Done (54/54 green)** |
| **Night 4.5 (`v4.5`)** | CPU Dueling Double-DQN RL planning brains for Freddy, Lefty & Mangle (`0.343 ms` p95 CPU, `notebooks/rl_animatronic_planner.ipynb`) | **Done (65/65 green)** |
| **Night 5 (`v5.0`-`v5.2`)** | Webcam Emotion Vision (`RAF-DB` two-stage `MobileNetV2`, `80.74%` test Acc, ECE `0.0251`, `35.5 ms` CPU) + 1993 Training Cassette, 3 horror themes, 4:00 AM Foxy Dual-Door Rampage, 6-unit Title showcase & OG 6 AM rolling clock ending | **Done (70/70 green)** |
| **Night 6 (`v6.0`)** | Player Habit Predictor & live online `SGDClassifier.partial_fit()` trained on real `player_sessions.csv` (`85.3%` Acc, `0.938` Blind-Spot AUC, `< 1 ms` CPU) driving Bonnie's dual-hall blind-spot flanking (`notebooks/player_habit_predictor.ipynb`) | **Done (76/76 green)** |
