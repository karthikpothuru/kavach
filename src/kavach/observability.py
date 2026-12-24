"""Sanitized, correlated JSONL events for local diagnostics and the chat monitor."""

import hashlib
import json
import re
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from threading import RLock
from typing import Literal

from pydantic import Field

from insurance_poc.provider_metrics import provider_measurements
from kavach.domain import Contract
from kavach.repository import unique_id, utc_now
from kavach.telemetry import (
    AGENTS,
    EVENTS,
    GATES,
    MEASURES,
    MODELS,
    NODES,
    OUTCOMES,
    PROVIDERS,
    STATES,
    STATUSES,
    NoTelemetry,
    Observation,
    dimension,
    measurement,
)
from kavach.trace_lineage import lookup

EventType = Literal[
    "route_selected",
    "node_start",
    "node_end",
    "tool_start",
    "tool_end",
    "retrieval",
    "rule_result",
    "quote_rating",
    "transition",
    "checkpoint",
    "interrupt",
    "resume",
    "approval",
    "payment",
    "reconciliation",
    "issuance",
    "guardrail",
    "retry",
    "servicing",
    "error",
]
ENUM_FIELDS = {
    "rating_strategy", "rate_schedule", "rule_id", "rule_status", "rule_reason",
    "intent",
    "previous_state",
    "state",
    "outcome",
    "gate",
    "component",
    "payment_status",
    "explanation_source",
    "evidence_source",
    "invalidation",
}
NUMERIC_FIELDS = {
    "installment_paise", "min_coverage",
    "results",
    "attempt",
    "active_ms",
    "human_wait_ms",
    "proposal_version",
    "rule_count",
    "preference_version",
    "selection_version",
    "considered",
    "missing",
    "review_round",
}


def sanitized(attributes: dict) -> dict[str, str | int | float | list[str]]:
    output = {}
    for key, value in attributes.items():
        if (
            key in ENUM_FIELDS
            and isinstance(value, str)
            and re.fullmatch(r"[A-Z][A-Z_0-9]{0,48}", value)
        ):
            output[key] = value
        elif key in NUMERIC_FIELDS and isinstance(value, (int, float)) and 0 <= value < 1e12:
            output[key] = value
        elif key == "source_ids" and isinstance(value, list):
            output[key] = [
                item
                for item in value[:20]
                if isinstance(item, str) and re.fullmatch(r"[A-Z]{3}-[A-Z]{4}-[0-9]{3}", item)
            ]
        elif key == "filters" and isinstance(value, list):
            output[key] = [
                item
                for item in value[:20]
                if isinstance(item, str)
                and re.fullmatch(r"[a-z_]{2,32}:(?:eq|gt|gte|lt|lte|ne)", item)
            ]
    return output


def opaque(reference: str) -> str:
    return hashlib.sha256(reference.encode()).hexdigest()[:24]


class TraceEvent(Contract):
    schema_version: Literal[1] = 1
    event_id: str
    timestamp_utc: str
    correlation_id: str
    workflow_id: str | None = None
    thread_id: str
    agent_id: str
    node_id: str
    event_type: EventType
    status: Literal["started", "ok", "rejected", "failed"]
    duration_ms: float | None = Field(None, ge=0)
    provider_tokens: int | None = Field(None, ge=0)
    attributes: dict[str, str | int | float | list[str]]
    error_code: str | None = None


class TraceLog:
    def __init__(self, path: Path, *, telemetry=None, database=None):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.telemetry = NoTelemetry() if telemetry is None else telemetry
        self.lineage = database.resolve().as_uri() + "?mode=ro" if database else None

    def capture_provider(self, thread, workflow):
        if not self.telemetry.enabled:
            return nullcontext()
        return provider_measurements(partial(self._provider, thread, workflow))

    def _provider(self, thread, workflow, provider, model, duration, total, failed, event="provider", attempt=None):
        if event != "provider" and not getattr(self.telemetry, "local_only", False):
            event = "provider" if event == "timeout" else None
        self._external(
            thread,
            workflow,
            "enquiry",
            "model",
            event,
            "failed" if failed else "ok",
            duration,
            {"attempt": attempt},
            provider=provider,
            model=model,
            provider_tokens=total,
        )

    def _external(
        self,
        thread,
        workflow,
        agent,
        node,
        event,
        status,
        duration,
        attributes,
        *,
        provider=None,
        model=None,
        provider_tokens=None,
    ):
        if not (
            self.telemetry.enabled
            and self.lineage
            and event in EVENTS
            and agent in AGENTS
            and node in NODES
            and status in STATUSES
        ):
            return
        try:
            if event in {"checkpoint", "retry", "quote_rating", "guardrail"} and not getattr(self.telemetry, "local_only", False):
                return
            reference = lookup(self.lineage, thread, workflow)
            if reference is None:
                return
            outcome = attributes.get("outcome")
            state = attributes.get("state")
            gate = attributes.get("gate")
            measurements = {
                key: number
                for key in MEASURES
                if (number := measurement(attributes.get(key))) is not None
            }
            if measurement(provider_tokens) is not None:
                measurements["provider_tokens"] = provider_tokens
            if event == "retrieval" and isinstance(attributes.get("filters"), list):
                measurements["filter_count"] = len(attributes["filters"])
            scores = attributes.get("scores", ())
            documents = tuple(
                (doc, scores[i] if i < len(scores) else None)
                for i, doc in enumerate(attributes.get("source_ids", ())[:5])
            )
            self.telemetry.emit(
                Observation(
                    reference,
                    str(agent),
                    str(node),
                    str(event),
                    str(status),
                    duration_ms=measurement(duration),
                    outcome=str(outcome)
                    if isinstance(outcome, str) and outcome in OUTCOMES
                    else None,
                    state=str(state) if isinstance(state, str) and state in STATES else None,
                    gate=str(gate) if isinstance(gate, str) and gate in GATES else None,
                    provider=provider if dimension(provider, PROVIDERS) else None,
                    model=model if dimension(model, MODELS) else None,
                    measures=tuple(measurements.items()),
                    documents=documents,
                    version=attributes.get("rate_schedule") or attributes.get("ruleset"),
                    payment=attributes.get("payment_status"),
                )
            )
        except Exception:
            # Optional export must have no effect on the app or its local audit.
            return

    def close(self):
        try:
            self.telemetry.close()
        except Exception:
            return

    def event(
        self,
        thread: str,
        reference: str,
        agent: str,
        node: str,
        event_type: EventType,
        status: Literal["started", "ok", "rejected", "failed"],
        *,
        workflow: str | None = None,
        duration: float | None = None,
        error: str | None = None,
        **attributes,
    ) -> None:
        if error is not None and not re.fullmatch(r"[A-Z][A-Z_0-9]{0,48}", error):
            error = "SANITIZED_ERROR"
        for value in (agent, node):
            if not re.fullmatch(r"[a-z][a-z_0-9]{0,32}", value):
                raise ValueError("Unregistered trace location.")
        entry = TraceEvent(
            event_id=unique_id(),
            timestamp_utc=utc_now().isoformat(),
            correlation_id=opaque(reference),
            workflow_id=opaque(workflow) if workflow else None,
            thread_id=opaque(thread),
            agent_id=agent,
            node_id=node,
            event_type=event_type,
            status=status,
            duration_ms=duration,
            attributes=sanitized(attributes),
            error_code=error,
        )
        with self.lock, self.path.open("a", encoding="utf-8", newline="\n") as output:
            output.write(entry.model_dump_json() + "\n")
        self._external(thread, workflow, agent, node, event_type, status, duration, attributes)

    def thread_events(self, thread: str) -> list[TraceEvent]:
        target = opaque(thread)
        found = []
        with self.lock:
            if not self.path.is_file():
                return []
            with self.path.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        raw = json.loads(line)
                        if raw["thread_id"] == target:
                            found.append(TraceEvent.model_validate(raw))
                    except (KeyError, ValueError):
                        # A process can end during the final append.
                        continue
        return found


def metrics(events: list[TraceEvent]) -> dict:
    operations = [
        item for item in events if item.event_type == "node_end" and item.duration_ms is not None
    ]
    times = sorted(item.duration_ms for item in operations)
    delays = [
        item.attributes["human_wait_ms"]
        for item in events
        if item.event_type == "resume" and "human_wait_ms" in item.attributes
    ]
    return {
        "operations": len(operations),
        "p50_ms": median(times) if times else None,
        "p95_ms": times[(len(times) * 95 + 99) // 100 - 1] if times else None,
        "human_wait_p50_ms": median(delays) if delays else None,
        "provider_tokens": None,
        "reconciliations": sum(item.event_type == "reconciliation" for item in events),
    }
