"""Linux operator commands. Never echo private configuration or exception bodies."""

import fcntl
import ctypes
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "deployment/ubuntu"), str(ROOT / "src"), str(ROOT)]
from providers import atomic, operate, secret  # noqa: E402

HOME = Path(os.environ["KAVACH_HOME"])
DATA = HOME / "data"
APP = HOME / "app/bin/python"
SERVER = HOME / "phoenix/bin/python"
PORT = {"phoenix": 6006, "customer": 8501, "reviewer": 8502}
if __name__ == "__main__":
    os.environ.update(
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        KAVACH_RUNTIME=str(DATA / "runtime"),
        KAVACH_PROVIDER_CONFIG=str(HOME / "providers.yaml"),
        KAVACH_PROVIDER_MODE="live",
        MAAS_API_KEY_SOURCE="file",
        MAAS_API_KEY_FILE=str(HOME / "maas.key"),
        ANONYMIZED_TELEMETRY="False",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        LANGFUSE_TRACING_ENABLED="false",
        OTEL_SDK_DISABLED="true",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        KAVACH_TRACE_SYNTHETIC="true",
        KAVACH_OBSERVABILITY_CONFIG=str(ROOT / "config/kavach-phoenix.example.yaml"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )


def pidfile(name):
    return HOME / (name + ".pid")


def identity(pid):
    proc = Path("/proc") / str(pid)
    text = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    if text[0] == "Z":
        raise ProcessLookupError
    return [pid, text[19], Path("/proc/sys/kernel/random/boot_id").read_text().strip()]


def current(name):
    file = pidfile(name)
    if not file.exists():
        return None
    info = json.loads(file.read_text())
    try:
        if identity(info[0]) != info:
            return None
    except (ProcessLookupError, FileNotFoundError):
        return None
    return info[0]


def stop(name):
    pid = current(name)
    if not pid:
        return
    lib = ctypes.CDLL(None)
    fd = lib.pidfd_open(pid, 0)
    if fd < 0:
        raise RuntimeError
    try:
        if current(name) != pid:
            raise RuntimeError
        if lib.pidfd_send_signal(fd, signal.SIGTERM, None, 0) != 0:
            raise RuntimeError
    finally:
        os.close(fd)
    for _ in range(160):
        if not current(name):
            print(name, "stopped")
            return
        time.sleep(0.25)
    raise SystemExit("Graceful stop timed out. Inspect this deployment before continuing.")


def ready(name):
    conn = HTTPConnection("127.0.0.1", PORT[name], timeout=2)
    try:
        conn.request("GET", "/" if name == "phoenix" else "/_stcore/health")
        with conn.getresponse() as r:
            body = r.read(100000)
            return r.status == 200 and (
                b'allowExternalResources: Boolean("False" == "True")' in body
                if name == "phoenix"
                else body.strip() == b"ok"
            )
    except OSError:
        return False
    finally:
        conn.close()


def start(name, background, lock):
    if current(name):
        if not ready(name):
            raise SystemExit("Tracked process unhealthy. Inspect status.")
        print(name, "already running")
        return
    for port in [6006, 4317] if name == "phoenix" else [PORT[name]]:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
    env = os.environ.copy()
    if name != "phoenix" and not current("phoenix"):
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind(("127.0.0.1", 6006))
    if name != "customer":
        for k in ("MAAS_API_KEY_FILE", "MAAS_API_KEY_SOURCE", "KAVACH_PROVIDER_CONFIG"):
            env.pop(k, None)
    if name == "phoenix":
        args = [str(SERVER), "-I", "-B", "scripts/phoenix351.py", "serve"]
    else:
        entry = "ui.py"
        if name == "customer":
            operate("startup", HOME)
        else:
            entry = "reviewer_ui.py"
            env["KAVACH_REVIEWER_KEY"] = secret("Reviewer credential (hidden): ")
        args = [
            str(APP),
            "-m",
            "streamlit",
            "run",
            "src/kavach/" + entry,
            "--server.address=127.0.0.1",
            "--server.port=" + str(PORT[name]),
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
        ]
    DATA.mkdir(exist_ok=True)
    proc = subprocess.Popen(
        args,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=background,
    )
    try:
        atomic(pidfile(name), json.dumps(identity(proc.pid)).encode())
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError
            if ready(name):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
        raise
    print(name, "ready on 127.0.0.1", PORT[name], flush=True)
    if not background:
        fcntl.flock(lock, fcntl.LOCK_UN)

        def terminate(*_):
            if proc.poll() is None:
                proc.terminate()

        signal.signal(signal.SIGTERM, terminate)
        try:
            proc.wait()
        except KeyboardInterrupt:
            terminate()
            proc.wait(timeout=40)


def inventory(root):
    result = {}
    if not root.is_dir() or root.is_symlink():
        raise ValueError
    for file in root.rglob("*"):
        if file.is_symlink():
            raise ValueError
        if file.is_dir():
            continue
        if not file.is_file():
            raise ValueError
        with file.open("rb") as f:
            if f.read(16) == b"SQLite format 3\0":
                with sqlite3.connect(file.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
                    if db.execute("pragma integrity_check").fetchall() != [("ok",)]:
                        raise ValueError
            f.seek(0)
            result[file.relative_to(root).as_posix()] = (
                __import__("hashlib").file_digest(f, "sha256").hexdigest()
            )
    if not result:
        raise ValueError
    return result


def transfer(folder, backup):
    if (
        not folder.is_absolute()
        or folder.resolve() != folder
        or folder.is_relative_to(HOME)
        or HOME.is_relative_to(folder)
    ):
        raise SystemExit("Use a private absolute path outside KAVACH_HOME.")
    if backup:
        before = inventory(DATA)
        folder.mkdir(mode=0o700)
        shutil.copytree(DATA, folder / "data", symlinks=True)
        if inventory(folder / "data") != before or inventory(DATA) != before:
            raise ValueError
        atomic(folder / "inventory.json", json.dumps(before, sort_keys=True).encode())
    else:
        if DATA.exists():
            raise SystemExit(
                "Restore requires an unused data directory. Select a fresh installation."
            )
        before = json.loads((folder / "inventory.json").read_text())
        if inventory(folder / "data") != before:
            raise ValueError
        stage = Path(tempfile.mkdtemp(dir=HOME)) / "verified"
        shutil.copytree(folder / "data", stage, symlinks=True)
        if inventory(stage) != before:
            raise ValueError
        stage.rename(DATA)
    print("Verified files", len(before))


def run(action, options, lock):
    running = [name for name in PORT if current(name)]
    if action.startswith("start_"):
        if options not in ([], ["--background"]):
            raise ValueError
        names = list(PORT) if action == "start_all" else [action[6:]]
        try:
            for name in names:
                start(name, action == "start_all" or bool(options), lock)
        except BaseException:
            for name in reversed(names):
                if name not in running:
                    stop(name)
            raise
    elif action == "status":
        if options not in ([], ["--probe"]):
            raise ValueError
        for name in PORT:
            print(
                name,
                "ready"
                if name in running and ready(name)
                else "unhealthy"
                if name in running
                else "not managed",
            )
        if options:
            if "phoenix" not in running or not ready("phoenix"):
                raise SystemExit("Start the isolated server first")
            subprocess.run([str(APP), "-m", "scripts.check_phoenix351", "--benchmark"], check=True)
    elif action in ("backup_runtime", "restore_runtime"):
        if running or len(options) != 1:
            raise SystemExit("Stop managed services first and supply one backup path.")
        transfer(Path(options[0]), action == "backup_runtime")
    elif options:
        raise ValueError
    elif action == "stop_all":
        for name in reversed(PORT):
            stop(name)
    elif action in ("configure", "ingest", "check_providers", "rotate_credentials"):
        if action != "check_providers" and any(x in running for x in ("reviewer", "customer")):
            raise SystemExit("Stop both portals before changing settings, ingesting or rotating.")
        operate(action, HOME)
    elif action in ("run_regression", "run_golden_eval"):
        if running:
            raise SystemExit("Stop services first to isolate testing.")
        jobs = HOME / "reports"
        jobs.mkdir(exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MAAS_", "KAVACH_"))}
        env["KAVACH_TEST_WORKERS"] = "2"
        dest = jobs / (action + "-" + secrets.token_hex(6))
        print("Output", dest, flush=True)
        if action == "run_regression":
            subprocess.run([str(APP), "-m", "ruff", "check", "."], env=env, check=True)
            subprocess.run(
                [str(APP), "-m", "pytest", "-q", "deployment/ubuntu/test_deployment.py"],
                env=env,
                check=True,
            )
            args = ["scripts/verify_v350.py", str(dest)]
        else:
            args = ["-m", "scripts.run_as7_lab1", str(dest)]
        subprocess.run([str(APP)] + args, env=env, check=True)
        if action == "run_golden_eval":
            recent = max(jobs.glob("run_regression-*"), key=lambda f: f.stat().st_mtime)
            subprocess.run(
                [str(APP), "deployment/ubuntu/golden.py", str(recent), str(dest)],
                env=env,
                check=True,
            )
    else:
        raise ValueError


if __name__ == "__main__":
    action = sys.argv[1]
    try:
        with (HOME / "manage.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(action, sys.argv[2:], lock)
    except Exception:
        print(
            action,
            "failed. Check prerequisites, configuration, model dimensions, ports, credentials and private storage. No exception details logged.",
            file=sys.stderr,
        )
        sys.exit(1)
