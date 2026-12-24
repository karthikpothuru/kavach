"""Optional, synthetic-only Langfuse OTLP exporter with an explicit wire schema."""

from base64 import b64encode
from dataclasses import dataclass, field
from http.client import HTTPSConnection
from json import dumps
from math import isfinite
from os import environ
from pathlib import Path
from queue import Empty, Full, Queue
import re
from secrets import token_hex
from ssl import create_default_context
from threading import Event, Thread
from time import time_ns

import yaml


EVENTS = {
    "checkpoint", "retry", "quote_rating", "guardrail", "timeout",
    "route_selected",
    "node_end",
    "tool_end",
    "retrieval",
    "rule_result",
    "interrupt",
    "resume",
    "approval",
    "payment",
    "reconciliation",
    "issuance",
    "servicing",
    "provider",
}
AGENTS = {"supervisor", "enquiry", "proposal", "underwriting", "purchase", "issuance"}
NODES = {
    "dispatch",
    "recover",
    "retrieve",
    "recommendation",
    "registration_preview",
    "needs_assessment",
    "age_results",
    "product_results",
    "declaration_results",
    "validation",
    "business",
    "human_gate",
    "review_apply",
    "select",
    "quote",
    "submit",
    "approval",
    "payment",
    "reconcile",
    "recover_payment",
    "issue",
    "certificate",
    "reverse",
    "service",
    "model",
    "embedding",
}
PROVIDERS = {"ollama", "maas", "openai", "gemini"}
MODELS = {"qwen2.5:7b", "nomic-embed-text"}
STATUSES = {"started", "ok", "rejected", "failed"}
OUTCOMES = {
    "ELIGIBLE",
    "APPROVED",
    "REFER_FOR_REVIEW",
    "INELIGIBLE",
    "REJECTED",
    "NEEDS_INFORMATION",
    "APPROVE",
    "REJECT",
    "REQUEST_INFO",
    "GROUNDED",
    "CLARIFY",
    "UNAVAILABLE",
    "DENIED",
    "AUTHORIZED",
}
STATES = {"APPLIED", "PENDING", "CONFLICT"}
GATES = {"G01", "G02", "G03", "REVIEW"}
MEASURES = {
    "results",
    "rule_count",
    "review_round",
    "human_wait_ms",
    "filter_count",
    "provider_tokens",
    "attempt",
}
APPROVED_ORIGIN = re.compile(r"https://([a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?)")
OPAQUE = re.compile(r"[0-9a-f]{32}")
DEFAULT_CONFIG = {
    "enabled": False,
    "provider": "langfuse",
    "environment": "development",
    "capture_inputs": False,
    "capture_outputs": False,
    "capture_token_usage": True,
    "capture_latency": True,
    "mask_sensitive_data": True,
    "fail_open": True,
}


def new_lifecycle():
    return token_hex(16)


def measurement(value):
    if type(value) in (int, float) and 0 <= value < 1e12 and isfinite(value):
        return value
    return None


def dimension(value, allowed):
    return type(value) is str and value in allowed


def attribute(key, value):
    kind = {str: "stringValue", int: "intValue", float: "doubleValue"}[type(value)]
    return {"key": key, "value": {kind: str(value) if kind == "intValue" else value}}


@dataclass(frozen=True)
class Observation:
    lifecycle: str
    agent: str
    node: str
    event: str
    status: str
    duration_ms: float | None = None
    outcome: str | None = None
    state: str | None = None
    gate: str | None = None
    provider: str | None = None
    model: str | None = None
    measures: tuple[tuple[str, int | float], ...] = ()
    documents: tuple = ()
    version: str | None = None
    payment: str | None = None
    observed_at_ns: int = field(default_factory=time_ns, init=False)

    def wire(self) -> bytes:
        if (
            type(self.lifecycle) is not str
            or not OPAQUE.fullmatch(self.lifecycle)
            or self.lifecycle == "0" * 32
            or not dimension(self.event, EVENTS)
            or not dimension(self.agent, AGENTS)
            or not dimension(self.node, NODES)
            or not dimension(self.status, STATUSES)
        ):
            raise ValueError("Invalid observation")
        dimensions = [
            attribute("session.id", self.lifecycle),
            attribute("kavach.agent", self.agent),
            attribute("kavach.result", self.status),
        ]
        for key, value, allowed in (
            ("outcome", self.outcome, OUTCOMES),
            ("provider", self.provider, PROVIDERS),
            ("model", self.model, MODELS),
            ("state", self.state, STATES),
            ("gate", self.gate, GATES),
        ):
            if dimension(value, allowed):
                dimensions.append(attribute(f"kavach.{key}", value))
        measures = {key: value for key, value in self.measures if type(key) is str}
        for key in sorted(MEASURES & measures.keys()):
            if (value := measurement(measures[key])) is not None:
                # Millisecond timers cannot resolve smaller intervals than a nanosecond.
                if key == "human_wait_ms":
                    value = round(value, 6)
                dimensions.append(attribute(f"kavach.{key}", value))
        end = self.observed_at_ns
        duration = measurement(self.duration_ms)
        start = end
        if duration is not None:
            duration = round(duration, 6)
            start -= round(duration * 1_000_000)
            dimensions.append(attribute("kavach.active_ms", duration))
        span = {
            "traceId": new_lifecycle(),
            "spanId": token_hex(8),
            "name": f"{self.agent}.{self.node}.{self.event}",
            "kind": 1,
            "startTimeUnixNano": str(start),
            "endTimeUnixNano": str(end),
            "status": {"code": 2 if self.status == "failed" else 0},
            "attributes": dimensions,
        }
        return dumps(
            {
                "resourceSpans": [
                    {
                        "resource": {
                            "attributes": [
                                attribute("service.name", "kavach-as7"),
                                attribute("deployment.environment.name", "development"),
                            ]
                        },
                        "scopeSpans": [{"scope": {"name": "kavach"}, "spans": [span]}],
                    }
                ]
            },
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")


class LangfuseTransport:
    def __init__(self, host, public_key, secret_key):
        self._host = host
        self._authorization = "Basic " + b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self._context = create_default_context()

    def __call__(self, payload):
        connection = HTTPSConnection(self._host, timeout=2, context=self._context)
        try:
            connection.request(
                "POST",
                "/api/public/otel/v1/traces",
                body=payload,
                headers={
                    "Authorization": self._authorization,
                    "Content-Type": "application/json",
                    "x-langfuse-ingestion-version": "4",
                },
            )
            with connection.getresponse() as response:
                return 200 <= response.status < 300
        finally:
            connection.close()


class NoTelemetry:
    enabled = False

    def __init__(self, state="disabled"):
        self._state = state

    def emit(self, observation):
        pass

    def health(self):
        return {"state": self._state, "exported": 0, "dropped": 0, "failed": 0}

    def close(self):
        pass


class Telemetry:
    enabled = True

    def __init__(self, transport, *, capacity=256):
        self._transport = transport
        self._queue = Queue(maxsize=capacity)
        self._done = Event()
        self._exported = self._dropped = self._failed = 0
        self._worker = Thread(target=self._export, daemon=True, name="kavach-telemetry")
        self._worker.start()

    def emit(self, observation):
        if self._done.is_set() or type(observation) is not Observation:
            return
        try:
            self._queue.put_nowait(observation)
        except Full:
            self._dropped += 1

    def _export(self):
        while not self._done.is_set():
            try:
                observation = self._queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                if not self._transport(observation.wire()):
                    self._failed += 1
                else:
                    self._exported += 1
            except Exception:
                # Transport errors can include URLs, credentials and server data.
                self._failed += 1

    def health(self):
        return {
            "state": "degraded" if self._failed or self._dropped else "enabled",
            "exported": self._exported,
            "dropped": self._dropped,
            "failed": self._failed,
        }

    def close(self):
        self._done.set()
        self._worker.join(timeout=2)
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return
            self._dropped += 1


class StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep=deep)
        if len(values) != len(node.value):
            raise ValueError
        return values


def configure(env=None, *, runtime=None, transport=LangfuseTransport):
    env = environ if env is None else env
    path = env.get("KAVACH_OBSERVABILITY_CONFIG")
    if not path:
        return NoTelemetry()
    try:
        with Path(path).open(encoding="utf-8") as file:
            raw = file.read(8193)
        if len(raw) > 8192:
            return NoTelemetry("invalid configuration")
        document = yaml.load(raw, Loader=StrictLoader)
        if not isinstance(document, dict) or set(document) != {"observability"}:
            return NoTelemetry("invalid configuration")
        settings = document["observability"]
        if isinstance(settings, dict) and settings.get("provider") in ("none", "phoenix", "jsonl"):
            from kavach.local_spans import local
            return local(settings, env, runtime)
        if (
            not isinstance(settings, dict)
            or set(settings) != DEFAULT_CONFIG.keys()
            or any(
                type(settings[key]) is not type(value) or settings[key] != value
                for key, value in DEFAULT_CONFIG.items()
                if key != "enabled"
            )
            or type(settings["enabled"]) is not bool
        ):
            return NoTelemetry("invalid configuration")
        if not settings["enabled"]:
            return NoTelemetry()
        destination = env.get("KAVACH_TRACE_APPROVED_ENDPOINT", "")
        configured = env.get("LANGFUSE_BASE_URL", "")
        public_key = env.get("LANGFUSE_PUBLIC_KEY", "")
        secret_key = env.get("LANGFUSE_SECRET_KEY", "")
        host = APPROVED_ORIGIN.fullmatch(destination)
        if (
            env.get("KAVACH_TRACE_SYNTHETIC") != "true"
            or not host
            or configured != destination
            or not public_key
            or not secret_key
            or any(
                not key.isascii() or not key.isprintable() or len(key) > 256
                for key in (public_key, secret_key)
            )
        ):
            return NoTelemetry("approval or configuration missing")
        return Telemetry(transport(host[1], public_key, secret_key))
    except Exception:
        return NoTelemetry("invalid configuration")
