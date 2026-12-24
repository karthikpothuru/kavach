"""One-way, local-only transport for allowlisted KAVACH observations."""

import atexit
from csv import DictReader
from functools import lru_cache
from http.client import HTTPConnection
import json
from pathlib import Path
from queue import Empty
from secrets import token_hex
from time import monotonic

from filelock import FileLock

from kavach.telemetry import NoTelemetry, Telemetry

ENDPOINT = "http://127.0.0.1:6006/v1/traces"
PROJECT = "kavach-351-ubuntu"
RUN = token_hex(16)


@lru_cache(maxsize=1)
def catalogue():
    source = Path(__file__).resolve().parents[2] / "data/synthetic_insurance_policies_manifest.csv"
    with source.open(encoding="utf-8-sig") as f:
        return frozenset(r["doc_id"] for r in DictReader(f))


def record(observation):
    span = json.loads(observation.wire())["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    attrs = {}
    for pair in span.pop("attributes"):
        kind, value = next(iter(pair["value"].items()))
        attrs[pair["key"]] = int(value) if kind == "intValue" else value
    for key, value in tuple(attrs.items()):
        if type(value) in (float, int) and value >= 1_000_000_000:
            del attrs[key]
    attrs["kavach.run"] = RUN
    attrs["kavach.event_id"] = span["traceId"]
    attrs["openinference.span.kind"] = {
        "provider": "LLM",
        "timeout": "LLM",
        "retrieval": "RETRIEVER",
        "tool_end": "TOOL",
        "quote_rating": "TOOL",
    }.get(observation.event, "AGENT")
    if observation.event in {"provider", "timeout"}:
        if "kavach.provider_tokens" in attrs:
            attrs["llm.token_count.total"] = attrs["kavach.provider_tokens"]
        if "kavach.model" in attrs:
            attrs["llm.model_name"] = attrs["kavach.model"]
    for i, (doc, score) in enumerate(observation.documents[:5]):
        if type(doc) is str and doc in catalogue():
            attrs[f"retrieval.documents.{i}.document.id"] = doc
            if type(score) is float and 0 <= score <= 1:
                attrs[f"retrieval.documents.{i}.document.score"] = round(score, 6)
    for key, value, allowed in (
        (
            "version",
            observation.version,
            {"SYNTHETIC_RATES_V1", "ILLUSTRATIVE_RATES_V1", "synthetic-rules-v1", "lifecycle-v2"},
        ),
        (
            "payment_status",
            observation.payment,
            {"SUCCESS", "FAILED", "UNKNOWN", "PENDING", "TIMEOUT", "PROCESSING"},
        ),
    ):
        if type(value) is str and value in allowed:
            attrs["kavach." + key] = value
    span["attributes"] = attrs
    return span


def protobuf(span):
    from openinference.semconv.resource import ResourceAttributes
    from openinference.semconv.trace import SpanAttributes
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    request = ExportTraceServiceRequest()
    rs = request.resource_spans.add()
    for key, value in (
        (ResourceAttributes.PROJECT_NAME, PROJECT),
        ("service.name", "kavach-351"),
        ("deployment.environment.name", "ubuntu-local"),
    ):
        rs.resource.attributes.add(key=key).value.string_value = value
    scope = rs.scope_spans.add()
    scope.scope.name = "kavach"
    out = scope.spans.add(
        trace_id=bytes.fromhex(span["traceId"]),
        span_id=bytes.fromhex(span["spanId"]),
        name=span["name"],
        kind=1,
        start_time_unix_nano=int(span["startTimeUnixNano"]),
        end_time_unix_nano=int(span["endTimeUnixNano"]),
    )
    out.status.code = span["status"]["code"]
    for key, value in span["attributes"].items():
        if key == "openinference.span.kind":
            key = SpanAttributes.OPENINFERENCE_SPAN_KIND
        field = {str: "string_value", int: "int_value", float: "double_value"}[type(value)]
        setattr(out.attributes.add(key=key).value, field, value)
    return request.SerializeToString()


def post(data):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse

    conn = HTTPConnection("127.0.0.1", 6006, timeout=0.65)
    try:
        conn.request(
            "POST", "/v1/traces", body=data, headers={"Content-Type": "application/x-protobuf"}
        )
        with conn.getresponse() as response:
            return (
                response.status == 200
                and not ExportTraceServiceResponse.FromString(
                    response.read(4096)
                ).partial_success.rejected_spans
            )
    finally:
        conn.close()


class Local(Telemetry):
    local_only = True

    def __init__(self, directory, phoenix, capacity, limit, keep):
        self.directory = directory
        self.phoenix = phoenix
        self.limit = limit
        self.keep = keep
        self.stored = self.received = 0
        self.until = 0
        super().__init__(post, capacity=capacity)
        atexit.register(self.close)

    def _store(self, span):
        data = json.dumps(span, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        self.directory.mkdir(exist_ok=True, parents=True)
        if self.directory.resolve() != self.directory or len(data) > self.limit:
            raise ValueError
        files = [self.directory / f"safe-{i}.jsonl" for i in range(self.keep)]
        lock = self.directory / "writer.lock"
        if any(p.is_symlink() for p in [lock, *files]):
            raise ValueError
        with FileLock(str(lock), timeout=0.5):
            if files[0].exists() and files[0].stat().st_size + len(data) > self.limit:
                for i in reversed(range(1, self.keep)):
                    if files[i - 1].exists():
                        files[i - 1].replace(files[i])
            with files[0].open("ab") as f:
                f.write(data)
        self.stored += 1

    def _send(self, item):
        span = record(item)
        if self.phoenix:
            if monotonic() >= self.until:
                try:
                    if self._transport(protobuf(span)):
                        self._exported += 1
                        return
                except Exception:
                    pass
                self.until = monotonic() + 2
            self._failed += 1
        self._store(span)

    def _export(self):
        while not self._done.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                self._send(item)
            except Exception:
                self._dropped += 1
            finally:
                self._queue.task_done()

    def emit(self, observation):
        self.received += 1
        if self._done.is_set():
            self._dropped += 1
            return
        super().emit(observation)

    def health(self):
        return super().health() | {
            "received": self.received,
            "stored": self.stored,
            "queued": self._queue.qsize(),
        }

    def close(self):
        atexit.unregister(self.close)
        super().close()


def local(settings, env, runtime):
    if settings == {"provider": "none", "enabled": False} and settings["enabled"] is False:
        return NoTelemetry()
    provider = settings.get("provider")
    if provider not in ("phoenix", "jsonl") or type(settings.get("enabled")) is not bool:
        raise ValueError
    required = {"provider", "enabled", "capacity", "max_bytes", "files"}
    if provider == "phoenix":
        required.add("endpoint")
        if settings.get("endpoint") != ENDPOINT:
            raise ValueError
    if set(settings) != required:
        raise ValueError
    for key, low, high in (("capacity", 1, 1024), ("max_bytes", 4096, 8388608), ("files", 2, 10)):
        if type(settings[key]) is not int or not low <= settings[key] <= high:
            raise ValueError
    if not settings["enabled"]:
        return NoTelemetry()
    if (
        env.get("KAVACH_TRACE_SYNTHETIC") != "true"
        or not runtime
        or not Path(runtime).is_absolute()
    ):
        return NoTelemetry("approval or configuration missing")
    return Local(
        Path(runtime).resolve() / "observations",
        provider == "phoenix",
        settings["capacity"],
        settings["max_bytes"],
        settings["files"],
    )
