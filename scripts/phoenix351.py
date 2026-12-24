"""Run only a dedicated, offline Phoenix instance with its own SQLite working directory."""
import argparse
import os
from pathlib import Path
import socket
import sys
import threading
import time
import _thread


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["serve", "stop"])
    root = Path(os.environ["KAVACH_RUNTIME"]).resolve().parent / "phoenix"
    signal = root / "shutdown.flag"
    if parser.parse_args().action == "stop":
        signal.touch()
        return
    for port in (6006, 4317):
        with socket.socket() as check:
            check.bind(("127.0.0.1", port))
    root.mkdir(exist_ok=True, parents=True)
    if root.resolve() != root.absolute():
        raise SystemExit("Working directory must not be redirected")
    for name in list(os.environ):
        if name.startswith(("PHOENIX_", "OTEL_", "LANGFUSE_", "LANGCHAIN_", "LANGSMITH_",
                            "OPENAI_", "AWS_", "AZURE_", "GOOGLE_", "ANTHROPIC_")):
            del os.environ[name]
    os.environ.update(
        PHOENIX_WORKING_DIR=str(root),
        PHOENIX_HOST="127.0.0.1",
        PHOENIX_PORT="6006",
        PHOENIX_GRPC_PORT="4317",
        PHOENIX_ALLOW_EXTERNAL_RESOURCES="false",
        PHOENIX_TELEMETRY_ENABLED="false",
        OTEL_SDK_DISABLED="true",
        PYTHONDONTWRITEBYTECODE="1",
    )
    from phoenix.config import get_env_telemetry_enabled, get_env_allow_external_resources
    from phoenix.server.main import main as serve

    if get_env_telemetry_enabled() or get_env_allow_external_resources():
        raise SystemExit("Phoenix privacy controls unavailable")
    started = time.time_ns()

    def stop():
        while True:
            if signal.exists() and signal.stat().st_mtime_ns > started:
                _thread.interrupt_main()
                return
            time.sleep(0.5)

    threading.Thread(target=stop, daemon=True).start()
    sys.argv = ["phoenix", "serve"]
    serve()


if __name__ == "__main__":
    main()
