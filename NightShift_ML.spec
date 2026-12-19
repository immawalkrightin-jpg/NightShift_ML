from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).resolve()

def collect_tree(src_root: Path, dest_root: str):
    items = []
    skip_ext = {".fdmdownload", ".part", ".crdownload", ".zip"}
    for p in src_root.rglob("*"):
        if not p.is_file() or p.suffix.lower() in skip_ext:
            continue
        rel_parent = p.relative_to(src_root).parent
        dest = str(Path(dest_root) / rel_parent) if str(rel_parent) != "." else dest_root
        items.append((str(p), dest))
    return items

datas = (
    collect_tree(ROOT / "frontend", "frontend")
    + collect_tree(ROOT / "models", "models")
    + collect_data_files("shap", includes=["**/*.json"])
)

binaries = (
    collect_dynamic_libs("lightgbm")
    + collect_dynamic_libs("shap")
)

hiddenimports = (
    [
        "app", "features", "reason_codes", "sim_engine", "turbine_sim",
        "cmapss_features", "audio_features", "security_sim",
        "rl_policy", "emotion_vision", "player_habit",
        "uvicorn.logging", "uvicorn.loops.auto", "uvicorn.loops.asyncio",
        "uvicorn.protocols.http.auto", "uvicorn.protocols.http.h11_impl",
        "uvicorn.protocols.http.httptools_impl", "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan.on", "uvicorn.lifespan.off",
        "h11", "anyio._backends._asyncio",
        "PIL.Image", "PIL.JpegImagePlugin", "PIL.PngImagePlugin",
        "shap.explainers._tree", "shap._cext",
        "sklearn.calibration", "sklearn.ensemble._forest",
        "sklearn.linear_model._stochastic_gradient", "sklearn.svm",
        "sklearn.preprocessing._data", "sklearn.pipeline",
        "sklearn.compose._column_transformer", "sklearn.impute._base",
        "sklearn.utils._typedefs", "sklearn.utils._heap",
        "sklearn.utils._sorting", "sklearn.utils._vector_sentinel",
        "sklearn.neighbors._partition_nodes",
        "scipy.special._cdflib", "scipy.signal",
    ]
    + collect_submodules("lightgbm")
)

excludes = [
    "pytest", "jupyter", "notebook", "nbconvert", "nbformat", "ipykernel",
    "tkinter", "edge_tts", "cv2", "torchaudio", "torchvision", "triton",
]

a = Analysis(
    [str(ROOT / "src" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="NightShift_ML",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="NightShift_ML",
)
