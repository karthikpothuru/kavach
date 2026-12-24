"""Synthetic referral and servicing exercise with genuine cross-process correlation."""

import json
import os
from secrets import token_hex
import sqlite3
import subprocess
import sys

import pytest

from insurance_poc.provider_metrics import record_provider
from kavach.controller import Controller, command_from_view
from kavach.domain import BusinessError
from kavach.repository import BusinessRepository, unique_id
from kavach.telemetry import Telemetry
from scripts.smoke_v32_browser import seed
from test_as7_servicing import ask
from test_as7_telemetry import wait_for


def span(payload):
    return json.loads(payload)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]


def fields(item):
    return {row["key"]: next(iter(row["value"].values())) for row in item["attributes"]}


def finish(app, thread, token):
    for gate_type, action in (("G01", "approve"), ("G02", "accept"), ("G03", "authorize")):
        gate = app.controls(token, thread)["gate"]
        assert gate["gate"] == gate_type
        app.handle(
            token,
            thread,
            {"kind": "approval", "payload": gate | {"event_id": unique_id(), "action": action}},
        )
    for kind, extra in (("payment", {"payload": {"mode": "SUCCESS"}}), ("issue", {})):
        result = app.handle(
            token,
            thread,
            {
                "kind": kind,
                "command": command_from_view(thread, app.controls(token, thread), unique_id()),
                **extra,
            },
        )
        assert result.component.kind != "ERROR_CARD"
    policy = result.component.details["policy_id"]
    app.issuance.publish(token, thread, policy)
    return policy


def child_review(runtime, decision, *, enable):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import os
from pathlib import Path
import sys
from kavach.repository import unique_id
from kavach.reviewer import ReviewerService
from kavach.telemetry import Telemetry
service = ReviewerService(Path(sys.argv[1]))
def capture(payload):
    print(payload.decode(), flush=True)
    return True
if sys.argv[2] == "True":
    service.trace.telemetry = Telemetry(capture)
try:
    session = service.auth.login(os.environ["KAVACH_REVIEWER_KEY"])
    decision = json.load(sys.stdin) | {"event_id": unique_id(), "action": "approve"}
    assert service.submit(session, decision)["status"] == "approve"
    if service.trace.telemetry.enabled:
        from time import monotonic, sleep
        deadline = monotonic() + 3
        while not service.trace.telemetry.health()["exported"]:
            assert monotonic() < deadline
            sleep(.01)
finally:
    service.close()
""",
            str(runtime),
            str(enable),
        ],
        input=json.dumps({key: decision[key] for key in ("review_id", "version", "round")}),
        env=os.environ | {"PYTHONPATH": "src", "KAVACH_REVIEWER_KEY": token_hex(32)},
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout.splitlines()


def execute(runtime, *, enabled, unavailable=False):
    captured = []

    def capture(payload):
        captured.append(payload)
        if unavailable:
            raise TimeoutError("Synthetic exception contains KEY-CANARY and raw transport URL")
        return True

    app = Controller(runtime)
    if enabled:
        app.trace.telemetry = Telemetry(capture)
    try:
        thread, token = seed(app)
        workflow = app.controls(token, thread)["workflow"]["workflow_id"]
        ask(app, (thread, token, None), "What is term life insurance?")
        with app.trace.capture_provider(thread, workflow):
            record_provider("ollama", "qwen2.5:7b", 27.5, {"total_tokens": 41, "raw": token})
            record_provider("maas", "Private model token", 32.5, {"raw": "Private prompt"})
        decision = app.review_status(token, thread)
        assert decision["status"] == "pending"
        if enabled:
            wait_for(
                lambda: sum(span(item)["name"].endswith(".provider") for item in captured) >= 2
            )
        assert app.trace_history(token, thread)
    finally:
        app.close()
    reviewer = child_review(runtime, decision, enable=enabled)
    app = Controller(runtime)
    if enabled:
        app.trace.telemetry = Telemetry(capture)
    try:
        before = len(captured)
        for _ in range(7):
            assert app.review_status(token, thread)["status"] == "approve"
        assert app._poll_metrics["reads"] == 7 and app._poll_metrics["errors"] == 0
        assert len(captured) == before
        policy = finish(app, thread, token)
        response = ask(app, (thread, token, policy), "What is the grace period?")
        assert response.citations and response.citations[0].doc_id == "NTL-PURE-106"
        assert not response.allowed_actions
        if enabled:
            wait_for(lambda: any(".service.servicing" in span(item)["name"] for item in captured))
        with app.repository.read() as database:
            ledger = [
                database.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in ("payments", "policies", "certificates", "review_decisions")
            ]
            gates = [
                r[0]
                for r in database.execute(
                    "SELECT gate FROM approvals WHERE gate IN ('G01','G02','G03') ORDER BY gate"
                )
            ]
            assert app.trace_history(token, thread)
        if unavailable:
            wait_for(lambda: app.trace.telemetry.health()["failed"] > 0)
            health = app.trace.telemetry.health()
            assert health["state"] == "degraded" and "KEY-CANARY" not in repr(health)
        assert ledger == [1, 1, 1, 1] and gates == ["G01", "G02", "G03"]
        return (
            (ledger, gates, response.text),
            captured + [line.encode() for line in reviewer],
            (
                thread,
                workflow,
                token,
                policy,
                decision["review_id"],
            ),
        )
    finally:
        app.close()


def test_referral_recovery_and_trace_equivalence(tmp_path):
    off, none, _ = execute(tmp_path / "off", enabled=False)
    on, captured, identifiers = execute(tmp_path / "on", enabled=True)
    assert off == on and not none and captured
    all_bytes = b"".join(captured)
    for value in (
        *identifiers,
        "demo@example.test",
        "9000000000",
        "Demo Applicant",
        "Demo Nominee",
        "5,000,000",
        "Private model token",
        "Private prompt",
        "NTL-PURE-106",
    ):
        assert value.encode() not in all_bytes
    spans = [span(item) for item in captured]
    assert {fields(item)["kavach.agent"] for item in spans} == {
        "supervisor",
        "enquiry",
        "proposal",
        "underwriting",
        "purchase",
        "issuance",
    }
    assert len({item["traceId"] for item in spans}) == len(spans)
    assert len({item["spanId"] for item in spans}) == len(spans)
    by_action = {item["name"]: fields(item) for item in spans}
    review = by_action["underwriting.review_apply.reconciliation"]
    service = by_action["issuance.service.servicing"]
    payment = by_action["purchase.payment.payment"]
    assert review["session.id"] == service["session.id"] == payment["session.id"]
    assert service["kavach.outcome"] == "GROUNDED" and review["kavach.outcome"] == "APPROVE"
    assert any(
        item.get("kavach.gate") == "G01" and float(item["kavach.human_wait_ms"]) >= 0
        for item in map(fields, spans)
        if "kavach.human_wait_ms" in item
    )
    model = [fields(item) for item in spans if item["name"] == "enquiry.model.provider"]
    assert model[0]["kavach.provider_tokens"] == "41" and model[0]["kavach.active_ms"] == 27.5
    assert "kavach.provider_tokens" not in model[1] and "kavach.model" not in model[1]
    app = Controller(tmp_path / "on")
    try:
        with pytest.raises(BusinessError):
            app.review_status(review["session.id"], identifiers[0])
    finally:
        app.close()


def test_existing_database_gets_stable_additive_correlations(tmp_path):
    path = tmp_path / "kavach_business.db"
    original = BusinessRepository(path)
    thread, token = original.create_thread()
    with sqlite3.connect(path) as database:
        database.executescript(
            "DROP TRIGGER map_trace_thread; DROP TRIGGER map_trace_workflow;"
            "DROP TABLE trace_thread_lineage; DROP TABLE trace_workflow_lineage;"
            "PRAGMA user_version=6;"
        )
    from kavach.trace_lineage import lookup

    upgraded = BusinessRepository(path)
    uri = path.as_uri() + "?mode=ro"
    reference = lookup(uri, thread, None)
    assert reference and reference != thread and reference != token
    BusinessRepository(path)
    assert lookup(uri, thread, None) == reference
    with upgraded.read() as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == 8
        assert database.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_timeout_transport_cannot_repeat_a_business_action(tmp_path):
    outcome, captured, _ = execute(tmp_path, enabled=True, unavailable=True)
    assert outcome[0] == [1, 1, 1, 1]
    assert b"KEY-CANARY" not in b"".join(captured)
