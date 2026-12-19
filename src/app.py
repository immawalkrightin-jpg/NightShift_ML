"""API and web page. Run: python -m uvicorn app:app --app-dir src"""
import csv, json, logging, os, sys, threading, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from features import SENSORS, ERRORS, COMPS, build_features
from reason_codes import reasons

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
M = ROOT / "models"
FRONT = ROOT / "frontend"
read = lambda n: json.loads((M / n).read_text())
model, explainer = joblib.load(M / "model.joblib"), joblib.load(M / "explainer.joblib")
pipe = model.estimator.estimator
MODEL_NAME = type(pipe.named_steps["clf"]).__name__
schema, thresholds, meta = read("schema.json"), read("thresholds.json"), read("metadata.json")
parts = joblib.load(M / "components.joblib") if (M / "components.joblib").exists() else {}
LOG_FIELDS = ["timestamp_utc", "model_name", "machine_model", "age", "probability", "tier",
              "top_driver", "top_component", "latency_ms", "warnings_count"]
log_lock = threading.Lock()

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class Reading(Strict):
    datetime: datetime
    volt: float = Field(ge=0, le=500)
    rotate: float = Field(ge=0, le=1500)
    pressure: float = Field(ge=0, le=400)
    vibration: float = Field(ge=0, le=200)

class Request(Strict):
    model: Literal["model1", "model2", "model3", "model4"]
    age: int = Field(ge=0, le=50)
    days_since_replacement: dict[Literal["comp1", "comp2", "comp3", "comp4"], float]
    errors_last_24h: dict[Literal["error1", "error2", "error3", "error4", "error5"], int]
    readings: list[Reading] = Field(min_length=24, max_length=24)

    @model_validator(mode="after")
    def check(self):
        times = [r.datetime for r in self.readings]
        if any(b - a != timedelta(hours=1) for a, b in zip(times, times[1:])):
            raise ValueError("readings must be 24 consecutive hours")
        if set(self.days_since_replacement) != set(COMPS) or set(self.errors_last_24h) != set(ERRORS):
            raise ValueError("all 4 components and all 5 error codes are required")
        if min(*self.days_since_replacement.values(), *self.errors_last_24h.values()) < 0:
            raise ValueError("days and error counts cannot be negative")
        if max(self.errors_last_24h.values()) > 24:
            raise ValueError("error counts cannot exceed 24")
        return self

def to_features(r: Request):
    tel = pd.DataFrame([x.model_dump() for x in r.readings]).assign(machineID=1)
    tel["datetime"] = pd.to_datetime(tel["datetime"]).astype("datetime64[ns]")
    last = tel["datetime"].iloc[-1]
    errs = [(last, 1, e) for e, n in r.errors_last_24h.items() for _ in range(n)] + [(last, 0, "error1")]
    maint = pd.DataFrame([(last - pd.Timedelta(days=d), 1, c) for c, d in r.days_since_replacement.items()],
                         columns=["datetime", "machineID", "comp"])
    maint["datetime"] = maint["datetime"].astype("datetime64[ns]")
    errors = pd.DataFrame(errs, columns=["datetime", "machineID", "errorID"])
    errors["datetime"] = errors["datetime"].astype("datetime64[ns]")
    machines = pd.DataFrame([{"machineID": 1, "model": r.model, "age": r.age}])
    table = build_features(dict(telemetry=tel, errors=errors, maint=maint, machines=machines))
    return table[schema["features"]].tail(1)

def log_inference(row):
    path = Path(os.environ.get("INFERENCE_LOG", str(ROOT / "data" / "logs" / "inference_log.csv")))
    try:
        with log_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists() or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
    except OSError:
        # a locked or read-only log must not fail the prediction
        logging.exception("could not write the inference log")

app = FastAPI(title="Machine failure early warning")
app.mount("/vendor", StaticFiles(directory=FRONT / "vendor", check_dir=False), name="vendor")
app.mount("/assets", StaticFiles(directory=FRONT / "assets", check_dir=False), name="assets")

@app.exception_handler(RequestValidationError)
def invalid(_, exc):
    errs = exc.errors()
    code = 400 if any(e["type"] == "json_invalid" for e in errs) else 422
    details = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in errs]
    return JSONResponse({"error": "validation_error", "details": details}, status_code=code)

@app.get("/")
def page():
    shift = FRONT / "shift.html"
    return FileResponse(shift if shift.exists() else FRONT / "index.html")

@app.get("/lab")
def lab():
    return FileResponse(FRONT / "index.html")

@app.get("/shift.css")
def shift_styles():
    return FileResponse(FRONT / "shift.css", media_type="text/css")

@app.get("/shift.js")
def shift_script():
    return FileResponse(FRONT / "shift.js", media_type="text/javascript")

@app.get("/map3d.js")
def map3d_script():
    return FileResponse(FRONT / "map3d.js", media_type="text/javascript")

@app.get("/audio_fx.js")
def audio_fx_script():
    return FileResponse(FRONT / "audio_fx.js", media_type="text/javascript")

@app.get("/security3d.js")
def security3d_script():
    path = FRONT / "security3d.js"
    if not path.exists():
        raise HTTPException(404, "security3d.js not created yet")
    return FileResponse(path, media_type="text/javascript")

@app.get("/security.js")
def security_script():
    path = FRONT / "security.js"
    if not path.exists():
        raise HTTPException(404, "security.js not created yet")
    return FileResponse(path, media_type="text/javascript")

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)

@app.get("/styles.css")
def styles():
    return FileResponse(FRONT / "styles.css", media_type="text/css")

@app.get("/app.js")
def script():
    return FileResponse(FRONT / "app.js", media_type="text/javascript")

@app.get("/machine.glb")
def machine():
    path = M / "simple_centrifugal_pump_model.glb"
    if not path.exists():
        raise HTTPException(404, "no 3D model yet")
    return FileResponse(path, media_type="model/gltf-binary")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "model_version": meta["version"], "component_models": bool(parts)}

@app.get("/schema")
def get_schema():
    return {**schema, "thresholds": thresholds, "model_version": meta["version"]}

@app.get("/presets")
def presets():
    return read("presets_by_model.json")

@app.post("/predict")
def predict(r: Request):
    start = time.perf_counter()
    X = to_features(r)
    p = float(model.predict_proba(X)[0, 1])
    Z = pipe.named_steps["prep"].transform(X)
    sv = explainer.shap_values(Z)
    sv = sv[1] if isinstance(sv, list) else sv
    row = sv[0, :, 1] if sv.ndim == 3 else sv[0]
    top = sorted(zip(Z.columns, row), key=lambda kv: -abs(kv[1]))[:6]
    warnings = [f"{s} is outside the training range" for s in SENSORS
                if any(not schema["ranges"][s][0] <= getattr(x, s) <= schema["ranges"][s][1] for x in r.readings)]
    tier = "critical" if p >= thresholds["critical"] else "warning" if p >= thresholds["warn"] else "good"
    scores = {c: float(m.predict_proba(X)[0, 1]) for c, m in parts.items()}
    contributions = [{"feature": f, "value": float(Z[f].iloc[0]), "shap": float(v),
                      "direction": "raises" if v > 0 else "lowers"} for f, v in top]
    reason_list = reasons(Z.columns, row)
    latency = round((time.perf_counter() - start) * 1000, 2)
    log_inference({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "model_name": MODEL_NAME,
                   "machine_model": r.model, "age": r.age, "probability": p, "tier": tier,
                   "top_driver": top[0][0], "top_component": max(scores, key=scores.get) if scores else "",
                   "latency_ms": latency, "warnings_count": len(warnings)})
    return {"failure_probability_24h": p, "tier": tier, "contributions": contributions,
            "reasons": reason_list, "component_scores": scores, "warnings": warnings,
            "thresholds": thresholds, "model_version": meta["version"], "latency_ms": latency}


# ---- Night 2: plant simulator -------------------------------------------------
from sim_engine import PlantSimulator

pool_path = M / "pdm_replay_pool.json"
sim = PlantSimulator(model, pipe, explainer, parts, schema, thresholds, pool_path) if pool_path.exists() else None

class StepReq(Strict):
    force: bool = False

class ThrottleReq(Strict):
    throttle_pct: Literal[100, 60, 25]

class RerouteReq(Strict):
    source_line: Literal["A", "B"] | None

class ReplaceReq(Strict):
    comp: Literal["comp1", "comp2", "comp3", "comp4"]

class FreezeReq(Strict):
    frozen: bool

class InjectReq(Strict):
    pump_id: str
    comp: Literal["comp1", "comp2", "comp3", "comp4"]

def _sim():
    if sim is None:
        raise HTTPException(503, "replay pool not built")
    return sim

def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.get("/sim/state")
def sim_state():
    return _call(_sim().state)

@app.post("/sim/step")
def sim_step(req: StepReq = StepReq()):
    return _call(_sim().step, force=req.force)

@app.post("/sim/reset")
def sim_reset():
    return _call(_sim().reset)

@app.post("/sim/throttle")
def sim_throttle(req: ThrottleReq):
    return _call(_sim().set_throttle, req.throttle_pct)

@app.post("/sim/reroute")
def sim_reroute(req: RerouteReq):
    return _call(_sim().set_reroute, req.source_line)

@app.post("/sim/machines/{pump_id}/replace")
def sim_replace(pump_id: str, req: ReplaceReq):
    return _call(_sim().start_replace, pump_id, req.comp)

@app.post("/sim/freeze")
def sim_freeze(req: FreezeReq):
    return _call(_sim().set_freeze, req.frozen)

@app.post("/sim/inject")
def sim_inject(req: InjectReq):
    return _call(_sim().inject_fault, req.pump_id, req.comp)


# ---- Night 3: turbine ventilation ----------------------------------------------
@app.get("/turbine.glb")
def turbine_model():
    path = M / "turbine_dynamo.glb"
    if not path.exists():
        raise HTTPException(404, "no turbine 3D model yet")
    return FileResponse(path, media_type="model/gltf-binary")

@app.get("/pizzaria.glb")
def pizzaria_model():
    path = M / "fnaf_ucn_map.glb"
    if not path.exists():
        raise HTTPException(404, "no facility 3D map model yet")
    return FileResponse(path, media_type="model/gltf-binary")

@app.get("/cmapss/schema")
def cmapss_schema():
    path = M / "cmapss" / "schema.json"
    if not path.exists():
        raise HTTPException(503, "cmapss model not trained")
    return json.loads(path.read_text())

@app.post("/sim/air-reroute")
def sim_air_reroute(req: RerouteReq):
    return _call(_sim().set_air_reroute, req.source_line)

@app.post("/sim/turbines/{turbine_id}/overhaul")
def sim_turbine_overhaul(turbine_id: str):
    return _call(_sim().start_turbine_overhaul, turbine_id)

@app.post("/sim/turbines/{turbine_id}/inject")
def sim_turbine_inject(turbine_id: str):
    return _call(_sim().inject_turbine_fault, turbine_id)


# ---- Night 4: security & audio ML ----
import base64
import wave
from fastapi import Request as FastAPIRequest

class DoorReq(Strict):
    side: Literal["left", "right", "vent"]
    closed: bool

class ViewReq(Strict):
    view: Literal["office", "cctv", "terminal"]

class CamReq(Strict):
    cam_id: Literal["CAM_01", "CAM_02", "CAM_03", "CAM_04", "CAM_05", "CAM_06", "CAM_07", "CAM_08",
                    "VENT_01", "VENT_02", "VENT_03", "VENT_04", "VENT_05"]

class UnitReq(Strict):
    unit_id: Literal["UNIT-01", "UNIT-02", "UNIT-03", "UNIT-04", "UNIT-05", "UNIT-06"]

class NightReq(Strict):
    night: Literal[1, 2, 3, 4]

class SnareReq(Strict):
    cam_id: Literal["VENT_02", "VENT_03", "VENT_04"] | None = None

class RLToggleReq(Strict):
    enabled: bool

ANIMATRONIC_FILES = {
    1: "freddy_fazbear__fnaf_ar_special_delivery.glb",
    2: "bonnie__fnaf_ar_special_delivery.glb",
    3: "lefty_2019_beta_-_fnaf_ar_special_delivery.glb",
    4: "mangle_-_fnaf_ar_special_delivery.glb",
    5: "chica__fnaf_ar_special_delivery.glb",
    6: "fnaf_help_wanted__nightmare_foxy.glb",
}

@app.get("/animatronic_{slot}.glb")
def animatronic_model(slot: int):
    name = ANIMATRONIC_FILES.get(slot)
    path = (M / name) if name else None
    if path is None or not path.exists():
        raise HTTPException(404, f"no animatronic model for slot {slot}")
    return FileResponse(path, media_type="model/gltf-binary")

async def _read_wav_payload(req: FastAPIRequest) -> tuple[bytes, str | None]:
    model_choice = req.query_params.get("model")
    if req.headers.get("content-type", "").lower().startswith("application/json"):
        try:
            data = json.loads(await req.body())
            raw = base64.b64decode(data["audio_b64"], validate=True)
            model_choice = data.get("model_choice") or model_choice
        except (ValueError, KeyError, TypeError):
            raise HTTPException(400, "invalid or empty wav payload")
    else:
        raw = await req.body()
    if model_choice not in (None, "mel_cnn", "mfcc"):
        raise HTTPException(422, "model_choice must be mel_cnn or mfcc")
    if len(raw) < 44:
        raise HTTPException(400, "invalid or empty wav payload")
    return raw, model_choice

def _security():
    s = _sim()
    if s.security is None:
        raise HTTPException(503, "audio security model not trained")
    return s.security

@app.get("/audio/schema")
def audio_schema():
    path = M / "audio" / "schema.json"
    if not path.exists():
        raise HTTPException(503, "audio security model not trained")
    return json.loads(path.read_text())

@app.get("/sim/audio/clip/{clip_id}")
def sim_audio_clip(clip_id: str):
    try:
        path = _security().clip_path(clip_id)
    except ValueError as e:
        raise HTTPException(404, str(e))
    if not path.exists():
        raise HTTPException(404, "audio clip not found")
    return FileResponse(path, media_type="audio/wav")

@app.post("/predict/audio")
async def predict_audio(req: FastAPIRequest, model: Literal["mel_cnn", "mfcc"] | None = None):
    raw, choice = await _read_wav_payload(req)
    try:
        return _security().classifier.classify(raw, model_choice=choice or model, check_silence=False)
    except (ValueError, OSError, wave.Error) as e:
        raise HTTPException(400, str(e))

@app.post("/sim/security/door")
def sim_security_door(req: DoorReq):
    return _call(_sim().set_door, req.side, req.closed)

@app.post("/sim/security/view")
def sim_security_view(req: ViewReq):
    return _call(_sim().set_view, req.view)

@app.post("/sim/security/camera")
def sim_security_camera(req: CamReq):
    return _call(_sim().set_camera, req.cam_id)

@app.post("/sim/security/scan")
def sim_security_scan(req: CamReq):
    return _call(_sim().scan_camera, req.cam_id)

@app.post("/sim/security/mic")
async def sim_security_mic(req: FastAPIRequest):
    raw, _ = await _read_wav_payload(req)
    try:
        return _call(_sim().process_mic_audio, raw)
    except (OSError, wave.Error) as e:
        raise HTTPException(400, str(e))

@app.post("/sim/security/inject")
def sim_security_inject(req: UnitReq):
    return _call(_sim().inject_security_threat, req.unit_id)

@app.post("/sim/security/night")
def sim_security_night(req: NightReq):
    return _call(_sim().set_night, req.night)

@app.post("/sim/security/snare")
def sim_security_snare(req: SnareReq):
    return _call(_sim().set_vent_snare, req.cam_id)

@app.post("/sim/security/pulse")
def sim_security_pulse(req: CamReq):
    return _call(_sim().trigger_pulse, req.cam_id)

@app.get("/rl/schema")
def rl_schema():
    s_path = M / "rl" / "schema.json"
    if not s_path.exists():
        raise HTTPException(503, "rl planning policies not trained")
    out = json.loads(s_path.read_text(encoding="utf-8"))
    m_path = M / "rl" / "metadata.json"
    if m_path.exists():
        out["metadata"] = json.loads(m_path.read_text(encoding="utf-8"))
    return out

@app.post("/sim/security/rl")
def sim_security_rl(req: RLToggleReq):
    return _call(_sim().set_rl_enabled, req.enabled)


# ---- Night 5: webcam emotion vision ----
import base64

_emotion_clf = None


def _emotion():
    global _emotion_clf
    if not (M / "emotion" / "emotion_cnn.pt").exists():
        raise HTTPException(503, "emotion vision model not trained")
    if _emotion_clf is None:
        from emotion_vision import EmotionVisionClassifier
        _emotion_clf = EmotionVisionClassifier(M / "emotion")
    return _emotion_clf


async def _read_image_payload(req: FastAPIRequest, default_require_face: bool = False) -> tuple[bytes, bool]:
    flag = req.query_params.get("require_face")
    if flag is not None and flag.strip().lower() in ("1", "true", "yes"):
        require_face = True
    elif flag is not None and flag.strip().lower() in ("0", "false", "no"):
        require_face = False
    else:
        require_face = default_require_face
    if req.headers.get("content-type", "").startswith("application/json"):
        try:
            data = await req.json()
            b64 = data["image_b64"]
            if not isinstance(b64, str):
                raise TypeError("image_b64 must be a string")
            if "base64," in b64:
                b64 = b64.split("base64,", 1)[1]
            raw = base64.b64decode(b64, validate=True)
            if "require_face" in data:
                require_face = bool(data["require_face"])
        except (ValueError, KeyError, TypeError):
            raise HTTPException(400, "invalid or empty image payload")
    else:
        raw = await req.body()
    if len(raw) < 64:
        raise HTTPException(400, "invalid or empty image payload")
    return raw, require_face


@app.get("/emotion/schema")
def emotion_schema():
    s_path = M / "emotion" / "schema.json"
    if not s_path.exists():
        raise HTTPException(503, "emotion vision model not trained")
    out = json.loads(s_path.read_text(encoding="utf-8"))
    m_path = M / "emotion" / "metadata.json"
    if m_path.exists():
        out["metadata"] = json.loads(m_path.read_text(encoding="utf-8"))
    out["model_ready"] = (M / "emotion" / "emotion_cnn.pt").exists()
    return out


@app.post("/predict/emotion")
async def predict_emotion(req: FastAPIRequest):
    raw, require_face = await _read_image_payload(req, default_require_face=False)
    try:
        return _emotion().predict(raw, require_face=require_face)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/sim/security/emotion")
async def sim_security_emotion(req: FastAPIRequest):
    raw, require_face = await _read_image_payload(req, default_require_face=True)
    try:
        res = _emotion().predict(raw, require_face=require_face)
    except ValueError as e:
        raise HTTPException(400, str(e))
    prev = float(_security().emotion_modifier)
    if res["face_detected"]:
        blended = round(0.60 * prev + 0.40 * float(res["emotion_modifier"]), 3)
    else:
        blended = round(0.75 * prev + 0.25 * 1.0, 3)
    state = _call(_sim().set_emotion_modifier, blended, res["emotion"])
    res["smoothed_modifier"] = blended
    return {"emotion": res, "state": state}


# ---- Night 6: player habit predictor & online adaptation ----
class HabitToggleReq(Strict):
    enabled: bool


@app.get("/habit/schema")
def habit_schema():
    s_path = M / "habit" / "schema.json"
    if not s_path.exists():
        raise HTTPException(503, "player habit model not trained")
    out = json.loads(s_path.read_text(encoding="utf-8"))
    m_path = M / "habit" / "metadata.json"
    if m_path.exists():
        out["metadata"] = json.loads(m_path.read_text(encoding="utf-8"))
    out["model_ready"] = (M / "habit" / "habit_sgd.joblib").exists()
    return out


@app.post("/sim/security/habit")
def sim_security_habit(req: HabitToggleReq):
    return _call(_sim().set_habit_enabled, req.enabled)
