"""Run the web app locally until Ctrl+C: the API (uvicorn, auto-reload), the job worker, and the Vite
dev server for the React frontend (hot reload; it proxies /api to the API).

    uv run python scripts/dev.py            # make dev       -> open http://127.0.0.1:5173
    uv run python scripts/dev.py --fake     # make dev-fake: stand-in models, no weights or GPU needed
    uv run python scripts/dev.py --no-vite  # API + worker only; the API serves frontend/dist if it was built

The API listens on [server] host/port from config.toml (127.0.0.1:8000); docs at /api/docs.
Vite starts only once `make frontend-setup` has installed frontend/node_modules.
The worker does not auto-reload: restart this script after changing worker or model code.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import load_config  # noqa: E402
from app.settings import Settings  # noqa: E402


def _signal_group(p: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(p.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="weight-free stand-in models (sets GI_FAKE=1)")
    ap.add_argument("--host", help="override [server] host")
    ap.add_argument("--port", type=int, help="override [server] port")
    ap.add_argument("--no-reload", action="store_true", help="don't restart the API when code changes")
    ap.add_argument("--no-vite", action="store_true", help="don't start the Vite dev server")
    args = ap.parse_args()

    env = dict(os.environ)
    if args.fake:
        env["GI_FAKE"] = "1"
    settings = Settings.from_config(load_config())
    host, port = args.host or settings.host, args.port or settings.port
    api = [sys.executable, "-m", "uvicorn", "app.api:create_default_app", "--factory", "--app-dir", "backend",
           "--host", host, "--port", str(port)]
    if not args.no_reload:
        api += ["--reload", "--reload-dir", "backend/app"]
    worker = [sys.executable, "-m", "app.worker"]

    def stop(*_: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)   # also when started in the background (SIGINT ignored there)
    print(f"API    http://{host}:{port}/api/docs   (fake models: {args.fake or settings.fake})", flush=True)
    # API and worker stay in our process group (a Ctrl+C or a group kill reaches them directly)
    procs = [subprocess.Popen(api, cwd=ROOT, env=env), subprocess.Popen(worker, cwd=ROOT / "backend", env=env)]
    stop_signals = [signal.SIGINT, signal.SIGINT]   # uvicorn and the worker shut down cleanly on SIGINT
    own_group = [False, False]
    frontend = ROOT / "frontend"
    if not args.no_vite:
        npm = shutil.which("npm")
        if npm and (frontend / "node_modules").is_dir():
            procs.append(subprocess.Popen([npm, "run", "dev", "--", "--strictPort"], cwd=frontend,
                                          env={**env, "GI_API_URL": f"http://{host}:{port}"},
                                          start_new_session=True))   # npm -> sh -> vite: signal the group
            stop_signals.append(signal.SIGTERM)
            own_group.append(True)
            print("App    http://127.0.0.1:5173   (Vite, hot reload)", flush=True)
        else:
            print("App    not started: run `make frontend-setup` (needs Node 22+) for the Vite dev server", flush=True)
    elif (frontend / "dist" / "index.html").is_file():
        print(f"App    http://{host}:{port}/   (built frontend/dist)", flush=True)
    code = 0
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
        code = next(p.returncode for p in procs if p.poll() is not None) or 1
        print("one process exited; stopping the other", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        for p, sig, group in zip(procs, stop_signals, own_group, strict=True):
            if group:
                _signal_group(p, sig)        # also reaches vite if npm already exited
            elif p.poll() is None:
                p.send_signal(sig)
        deadline = time.monotonic() + 10
        for p, group in zip(procs, own_group, strict=True):
            try:
                p.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                if group:
                    _signal_group(p, signal.SIGKILL)
                else:
                    p.kill()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
