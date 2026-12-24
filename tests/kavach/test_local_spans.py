"""Windows candidate privacy contract. No real provider or network dependency."""

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Event, Thread

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
import pytest
import yaml

from insurance_poc.provider_metrics import record_provider, record_retry
from kavach import local_spans as ls
from kavach.telemetry import Observation, configure, new_lifecycle
from kavach.controller import Controller
from test_as7_servicing import issued, ask

CANARY = "Secret-Person-name@example.test"


def obs(**kwargs):
    return Observation(new_lifecycle(), "enquiry", "model", "provider", "ok", **kwargs)


def config(tmp_path, name="phoenix", **kw):
    path = tmp_path / "local.yaml"
    if name == "none":
        data = {"observability": {"provider": name, "enabled": False}}
    else:
        data = yaml.safe_load(Path(f"config/kavach-{name}.example.yaml").read_text())
    data["observability"].update(kw)
    path.write_text(yaml.safe_dump(data))
    return {"KAVACH_TRACE_SYNTHETIC": "true", "KAVACH_OBSERVABILITY_CONFIG": str(path)}


@pytest.mark.parametrize(
    "settings",
    [
        {"endpoint": "https://127.0.0.1:6006/v1/traces"},
        {"endpoint": ls.ENDPOINT + "?secret=" + CANARY},
        {"endpoint": "http://127.0.0.1@invalid:6006/v1/traces"},
        {"endpoint": "http://localhost:6006/v1/traces"},
        {"files": 1},
        {"capacity": True},
        {"max_bytes": 1},
        {"enabled": "yes"},
        {"capture_input": True},
        {"provider": "arbitrary"},
        {"enabled": False},
    ],
)
def test_closed(tmp_path, settings):
    assert not configure(config(tmp_path, **settings), runtime=tmp_path).enabled
    assert not (tmp_path / "observations").exists()


def test_off(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "HTTPConnection", lambda *a, **k: pytest.fail("network"))
    env = config(tmp_path)
    assert not configure(env).enabled
    assert not configure(env | {"KAVACH_TRACE_SYNTHETIC": "false"}, runtime=tmp_path).enabled
    with (tmp_path / "local.yaml").open("a") as f:
        print("  enabled: true", file=f)
    assert not configure(env, runtime=tmp_path).enabled
    assert not configure(config(tmp_path, "none"), runtime=tmp_path).enabled
    assert not configure({}).enabled


def test_collector(tmp_path, monkeypatch, caplog):
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            captured.append(
                (
                    self.path,
                    self.headers["Content-Type"],
                    self.rfile.read(int(self.headers["Content-Length"])),
                )
            )
            self.send_response(200 if len(captured) == 1 else 307)
            self.send_header("Location", "https://example.invalid")
            self.end_headers()

    real = ls.HTTPConnection
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:

        def redirect(host, port, timeout):
            assert (host, port) == ("127.0.0.1", 6006)
            return real(host, server.server_port, timeout=timeout)

        monkeypatch.setattr(ls, "HTTPConnection", redirect)
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        adapter = configure(config(tmp_path), runtime=tmp_path)
        for _ in range(2):
            adapter.emit(
                obs(
                    provider="ollama",
                    model="qwen2.5:7b",
                    outcome=CANARY,
                    measures=(
                        ("provider_tokens", 0),
                        ("results", 9000000000),
                        ("nested", {"baggage": CANARY}),
                    ),
                    documents=(("AML-HEAL-104", 0.52), (CANARY, 1.0)),
                    version="ILLUSTRATIVE_RATES_V1",
                    payment="SUCCESS",
                )
            )
        adapter.close()
        server.shutdown()
        t.join()
    assert len(captured) == 2 and adapter.health()["exported"] == adapter.stored == 1
    for path, kind, data in captured:
        assert path == "/v1/traces" and kind == "application/x-protobuf"
        assert CANARY.encode() not in data and b"9000000000" not in data
        span = ExportTraceServiceRequest.FromString(data).resource_spans[0].scope_spans[0].spans[0]
        assert (
            len(span.trace_id) == 16
            and not span.events
            and not span.links
            and not span.status.message
        )
        assert "llm.token_count.total" in {p.key for p in span.attributes}
        assert b"AML-HEAL-104" in data and b"document.score" in data
    safe = next(adapter.directory.glob("*.jsonl")).read_text()
    assert CANARY not in safe + caplog.text and "9000000000" not in safe
    assert "llm.token_count.total" not in ls.record(obs())["attributes"]


def test_down_and_invalid(tmp_path, caplog):
    adapter = configure(config(tmp_path), runtime=tmp_path)

    def fail(data):
        raise TimeoutError(CANARY)

    adapter._transport = fail
    adapter.emit(obs())
    adapter.emit(obs())
    adapter.emit(Observation(new_lifecycle(), CANARY, "model", "provider", "ok"))
    adapter.close()
    adapter.emit(obs())
    assert adapter.health() == dict(
        received=4, exported=0, dropped=2, stored=2, failed=2, queued=0, state="degraded"
    )
    assert CANARY not in caplog.text + next(adapter.directory.glob("*.jsonl")).read_text()


def test_pressure(tmp_path):
    adapter = configure(config(tmp_path, capacity=2), runtime=tmp_path)
    ready = Event()
    release = Event()

    def delay(data):
        ready.set()
        return release.wait(2)

    adapter._transport = delay
    adapter.emit(obs())
    assert ready.wait(2)
    for _ in range(8):
        adapter.emit(obs())
    release.set()
    adapter.close()
    assert adapter.health()["dropped"] == 6 and adapter.health()["exported"] == 3


def test_writers(tmp_path):
    env = config(tmp_path, "jsonl", max_bytes=4096, files=2)

    def write(_):
        a = configure(env, runtime=tmp_path)
        for _ in range(25):
            a.emit(obs())
        a.close()
        return a.stored

    with ThreadPoolExecutor(3) as pool:
        assert sum(pool.map(write, range(3))) == 75
    files = list((tmp_path / "observations").glob("*.jsonl"))
    assert len(files) == 2 and all(f.stat().st_size <= 4096 for f in files)
    ids = [json.loads(s)["traceId"] for f in files for s in f.read_text().splitlines()]
    assert len(set(ids)) == len(ids)


def test_reopen(tmp_path, monkeypatch):
    for k, v in config(tmp_path, "jsonl").items():
        monkeypatch.setenv(k, v)
    app = Controller(tmp_path)
    try:
        owner = issued(app)
        thread, token, policy = owner
        with app.trace.capture_provider(thread, None):
            record_retry(1)
            record_provider("ollama", "qwen2.5:7b", 1, failed=True, timed_out=True)
        ask(app, owner, "what is my policy number?")
    finally:
        app.close()
    app = Controller(tmp_path)
    try:
        assert policy in ask(app, owner, "what is my policy number?").text
    finally:
        app.close()
    data = (tmp_path / "observations/safe-0.jsonl").read_text()
    assert all(x not in data for x in [thread, token, policy])
    rows = [json.loads(x) for x in data.splitlines()]
    assert any(x["name"].endswith(".retry") for x in rows)
    assert any(x["name"].endswith(".timeout") for x in rows)
    serviced = [r["attributes"]["session.id"] for r in rows if r["name"].endswith(".servicing")]
    assert len(serviced) == 2 and len(set(serviced)) == 1
