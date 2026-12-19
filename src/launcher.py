"""Windows double-click entry point for NightShift_ML.exe."""
import argparse
import multiprocessing
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

# Path and log configuration (must run BEFORE importing app)
if getattr(sys, "frozen", False):
    exe_dir = Path(sys.executable).resolve().parent
    log_dir = exe_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LOG_DIR", str(log_dir))
    os.environ.setdefault("INFERENCE_LOG", str(log_dir / "inference_log.csv"))
    _bundle_dir = str(Path(sys._MEIPASS))
    if _bundle_dir not in sys.path:
        sys.path.append(_bundle_dir)
else:
    src_dir = Path(__file__).resolve().parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    log_dir = src_dir.parent / "data" / "logs"


def _find_open_port(start: int = 8000, end: int = 8010) -> int:
    """Return the first bindable port in [start, end], or start if none."""
    for port in range(start, end + 1):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", port))
                return port
        except OSError:
            continue
    return start


def _open_when_ready(url: str) -> None:
    """Poll /health until the server answers 200, then open the browser."""
    for _ in range(80):
        try:
            with urllib.request.urlopen(url + "/health", timeout=0.6) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            pass
        time.sleep(0.25)


def main() -> None:
    parser = argparse.ArgumentParser(description="NightShift_ML launcher")
    parser.add_argument("--port", type=int, default=0,
                        help="Port to serve on (0 = auto-pick in 8000..8010)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not open the browser automatically")
    args = parser.parse_args()

    port = args.port if args.port > 0 else _find_open_port(8000, 8010)
    url = f"http://127.0.0.1:{port}"

    print("=" * 60)
    print("  NightShift_ML v6.0 | Multi-Modal ML Control Room")
    print("=" * 60)
    print("  Loading 6 CPU ML pipelines (PdM, RUL, Audio, RL, Vision, Habit)...")

    import uvicorn
    from app import app as fastapi_app

    print(f"  Control Room : {url}")
    print(f"  Manual Lab   : {url}/lab")
    print(f"  Audit Logs   : {log_dir}")
    print("  Keep this window open while playing. Press Ctrl+C to quit.")

    if not args.no_browser and os.environ.get("NIGHTSHIFT_NO_BROWSER") != "1":
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()

    uvicorn.Server(
        uvicorn.Config(fastapi_app, host="127.0.0.1", port=port,
                       log_level="warning", access_log=False)
    ).run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
        if sys.stdin and sys.stdin.isatty():
            input("\nNightShift_ML stopped unexpectedly. Press Enter to exit...")
        raise
