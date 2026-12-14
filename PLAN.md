# NightShift_ML: Shift Plan & Build Log

Developer working notes for building a multi-modal night-shift control-room sim where real ML models run the building. Rule #1: every Night makes it to 6 AM with clean tests, offline-safe assets, and zero fake predictions.

## Architecture & Hard Rules

- **Maintenance Terminal (Wireframe Restaurant Map + On-Demand Blueprint):** Digitalized 3D wireframe of the real pizzeria shell (`fnaf_pizzaria.glb`, filtered to 22 `world_geometry_*` meshes = `8,500` tris) carrying continuous coolant & air pipelines with shared-`EdgesGeometry` wireframe instances of the real Pump (`simple_centrifugal_pump_model.glb`) and Turbine (`turbine_dynamo.glb`) models mounted inline. Clicking a flagged alert/node smoothly zooms in and opens a classic dark-blue CAD blueprint inspector with specs, SHAP, timed **Replace / Overhaul**, and contextual **Reroute** (glows along the rerouted 3D pipeline and feeds `2.0x` physical strain straight into the backup machine's ML inputs).
- **Security Monitor (Office + Corridors + Animatronics ONLY):** Fixed low-VRAM CCTV cameras (`CAM 01` to `CAM 0N`), floor-plan switcher, static bursts, office doors, driven by Audio ML (`ESC-50`), Webcam Emotion Vision (`RAF-DB`), and stretch Player-Action AI.
- **Zero Code-Generated 3D Models:** Code never builds fake cylinder/box machines, rooms, or animatronics. Real GLBs come from Sketchfab/Blender via `frontend/assets/manifest.json`.
- **The Bite of 4 GB VRAM (`Quadro M2000M`):** GPU VRAM stays strictly for Three.js (one active camera rendered at a time, single GLBs `< 3-7 MB`, Map GLB architectural shell `8,500` tris without texture uploads in wireframe mode). All ML inference runs on CPU in FastAPI (`0 MB` VRAM).
- **External Audit Trail (`data/logs/`):** Append-only CSV/JSONL files verifiable outside the browser (`inference_log.csv`, `maintenance_events.csv`, `shift_telemetry.csv`, `shift_summaries.jsonl` live now; `security_incidents.csv` and `player_sessions.csv` added on Night 4).

## Six-Night Checklist

- [x] **Gate 0 (`archive_250k/`):** Proved first 250k CSV had no signal; pivoted to 5-table PdM.
- [x] **Night 1 (`v1.0`):** Cleaned duplicate notebooks & orphans, unified `data/` layout, calibrated `components.joblib`, added training `stats` to `schema.json`, built offline SCADA `/lab` with local Three.js r128, added `inference_log.csv`, verified 22/22 `pytest`.
- [x] **Night 2 (`v2.0`):** Built held-out Nov-Dec `pdm_replay_pool.json`, `PlantSimulator`, `/sim/*` routes, Maintenance Shift Terminal (`/`), timed Replace vs. Pipeline Reroute 2x strain, Room Temp danger, counterfactual logs, Diagnostic Hold, verified 32/32 `pytest`.
- [x] **Night 3 (`v3.0` - Done, 41/41 green):**
  - [x] **3A Core & Routes:** `cmapss_features.py`, `train_cmapss.py` (official `test_FD001` RMSE `16.30`, NASA score `450.0`, `6.79 ms` p95), `turbine_sim.py` (Oxygen + Air Reroute + Overhaul), `sim_engine.py` hookup, `/turbine.glb`, `/pizzaria.glb`, `/cmapss/schema`, `/sim/air-reroute`, `/sim/turbines/*` in `src/app.py`, `tests/test_cmapss.py`.
  - [x] **3B UI:** Full `fnaf_pizzaria.glb` wireframe pipeline map (`frontend/map3d.js`) with inline Pump + Turbine wireframe instances, smooth camera zoom-in on click/alert, glowing active coolant/air reroute pipes, classic dark-blue blueprint square grid (`#072052`), Oxygen/Airflow HUD + hypoxia veil, unified pump/turbine blueprint controller (`frontend/shift.js`).
- [ ] **Night 4 (`v4.0`):** `ESC-50` audio threat classifier (MFCC classical vs. PyTorch Mel-CNN), Office Desk with clickable `Screen_CCTV` + `Screen_Terminal`, FNaF CCTV map + animatronics, hallway acoustic scanner + optional live mic. *(Needs Animatronic + Office GLBs.)*
- [ ] **Night 5 (`v5.0`):** `RAF-DB` (`Dev-ShuvoAlok`) PyTorch MobileNetV2 trained on Colab GPU, local CPU inference via OpenCV + `/predict/emotion`, Fear/Surprise aggression + Neutral poker-face calm + lighting override toggle.
- [ ] **Night 6 (`v6.0`, Custom Night / Stretch):** Tabular player-action predictor trained on `data/logs/player_sessions.csv` + final asset drop-in + walkthrough guide.
