"""Exercise the optional transport using synthetic sentinels and no network."""

import json
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest

from kavach.telemetry import Observation, Telemetry, configure, new_lifecycle


SETTINGS = Path("config/kavach-observability.example.yaml").read_text(encoding="utf8")


def wait_for(predicate):
    deadline = monotonic() + 3
    while not predicate():
        assert monotonic() < deadline
        sleep(0.01)


def configured(tmp_path, **overrides):
    config = tmp_path / "telemetry.yaml"
    config.write_text(SETTINGS.replace("enabled: false", "enabled: true"), encoding="utf8")
    return {
        "KAVACH_OBSERVABILITY_CONFIG": str(config),
        "KAVACH_TRACE_APPROVED_ENDPOINT": "https://langfuse.example.invalid",
        "KAVACH_TRACE_SYNTHETIC": "true",
        "LANGFUSE_BASE_URL": "https://langfuse.example.invalid",
        "LANGFUSE_PUBLIC_KEY": "PUBLIC-TEST-SENTINEL",
        "LANGFUSE_SECRET_KEY": "SECRET-TEST-SENTINEL",
        **overrides,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"KAVACH_OBSERVABILITY_CONFIG": ""},
        {"KAVACH_TRACE_APPROVED_ENDPOINT": ""},
        {"KAVACH_TRACE_SYNTHETIC": "false"},
        {"LANGFUSE_BASE_URL": "https://other.example.invalid"},
        {"LANGFUSE_SECRET_KEY": ""},
        {
            "KAVACH_TRACE_APPROVED_ENDPOINT": "http://langfuse.example.invalid",
            "LANGFUSE_BASE_URL": "http://langfuse.example.invalid",
        },
        {
            "KAVACH_TRACE_APPROVED_ENDPOINT": "https://user:pass@langfuse.example.invalid",
            "LANGFUSE_BASE_URL": "https://user:pass@langfuse.example.invalid",
        },
        {
            "KAVACH_TRACE_APPROVED_ENDPOINT": "https://langfuse.example.invalid?token=secret",
            "LANGFUSE_BASE_URL": "https://langfuse.example.invalid?token=secret",
        },
    ],
)
def test_export_requires_matching_approved_https_and_synthetic_mode(tmp_path, overrides):
    adapter = configure(
        configured(tmp_path, **overrides, LANGCHAIN_TRACING_V2="true"),
        transport=lambda *args: pytest.fail("Transport must not initialize"),
    )
    adapter.emit(object())
    adapter.close()
    assert not adapter.enabled and adapter.health()["exported"] == 0


@pytest.mark.parametrize("value", ["true", "yes", '"false"'])
def test_unsafe_capture_settings_fail_closed(tmp_path, value):
    env = configured(tmp_path)
    config = Path(env["KAVACH_OBSERVABILITY_CONFIG"])
    config.write_text(
        config.read_text(encoding="utf8").replace(
            "capture_inputs: false", f"capture_inputs: {value}"
        ),
        encoding="utf8",
    )
    assert (
        configure(env, transport=lambda *args: pytest.fail("unsafe configuration")).health()[
            "state"
        ]
        == "invalid configuration"
    )


def test_final_wire_filters_private_fields_and_keeps_only_observed_measures(tmp_path):
    captured = []

    def capture(payload):
        captured.append(payload)
        return True

    adapter = configure(configured(tmp_path), transport=lambda *args: capture)
    lifecycle = new_lifecycle()
    try:
        adapter.emit(
            Observation(
                lifecycle,
                "underwriting",
                "review_apply",
                "reconciliation",
                "ok",
                duration_ms=12.5,
                outcome="Private Reviewer Notes",
                state="APPLIED",
                measures=(
                    ("human_wait_ms", 4000),
                    ("rule_count", float("inf")),
                    ("provider_tokens", 37),
                    ("premium", 2000),
                    ("results", {"prompt": "SECRET nested id"}),
                ),
            )
        )
        adapter.emit(
            Observation(
                "RAW-CUSTOMER-KEY",
                "enquiry",
                "retrieve",
                "retrieval",
                "ok",
            )
        )
        wait_for(lambda: adapter.health()["exported"] == adapter.health()["failed"] == 1)
        assert len(captured) == 1
        serialized = captured[0]
        for sentinel in (
            b"TEST-SENTINEL",
            b"Private Reviewer Notes",
            b"premium",
            b"SECRET",
            b"RAW-CUSTOMER-KEY",
            b"rule_count",
        ):
            assert sentinel not in serialized
        span = json.loads(serialized)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        assert span["name"] == "underwriting.review_apply.reconciliation"
        assert int(span["endTimeUnixNano"]) - int(span["startTimeUnixNano"]) == 12_500_000
        fields = {item["key"]: item["value"] for item in span["attributes"]}
        assert fields["session.id"] == {"stringValue": lifecycle}
        assert fields["kavach.provider_tokens"] == {"intValue": "37"}
        assert fields["kavach.human_wait_ms"] == {"intValue": "4000"}
    finally:
        adapter.close()


def test_exporter_saturation_and_outage_have_bounded_caller_cost():
    entered, release = Event(), Event()

    def unavailable(payload):
        entered.set()
        release.wait(5)
        raise TimeoutError("sensitive provider failure")

    adapter = Telemetry(unavailable, capacity=2)
    observation = Observation(new_lifecycle(), "proposal", "quote", "node_end", "ok")
    try:
        adapter.emit(observation)
        assert entered.wait(1)
        started = monotonic()
        for _ in range(30):
            adapter.emit(observation)
        assert monotonic() - started < 0.5
        assert adapter.health()["dropped"] == 28
        started = monotonic()
        adapter.close()
        assert monotonic() - started < 2.5
        assert adapter.health()["dropped"] == 30
    finally:
        release.set()
        wait_for(lambda: adapter.health()["failed"] == 1)
        adapter.close()


def test_inherited_auto_tracing_is_disabled_in_fresh_process():
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import kavach
from langsmith import utils
from kavach.telemetry import configure
assert not utils.tracing_is_enabled()
assert os.environ["OTEL_SDK_DISABLED"] == "true"
assert os.environ["LANGFUSE_TRACING_ENABLED"] == "false"
assert not configure().enabled
""",
        ],
        env=os.environ
        | {
            "PYTHONPATH": "src",
            "KAVACH_OBSERVABILITY_CONFIG": "",
            "LANGCHAIN_TRACING_V2": "true",
            "LANGSMITH_TRACING": "true",
            "LANGFUSE_TRACING_ENABLED": "true",
            "OTEL_SDK_DISABLED": "false",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "https://unapproved.invalid",
        },
        check=True,
        timeout=15,
        capture_output=True,
    )
    assert not result.stdout


def test_https_transport_validates_tls_and_does_not_follow_redirect(monkeypatch):
    import ssl

    from kavach.telemetry import LangfuseTransport

    sent = []

    class Redirect:
        status = 307

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class Connection:
        def __init__(self, host, *, timeout, context):
            assert host == "observer.example.invalid" and timeout == 2
            assert context.verify_mode is ssl.CERT_REQUIRED and context.check_hostname

        def request(self, method, path, *, body, headers):
            assert method == "POST" and path == "/api/public/otel/v1/traces"
            assert headers["Content-Type"] == "application/json"
            assert headers["Authorization"].startswith("Basic ")
            assert "SECRET-FIXTURE" not in repr(body)
            sent.append(path)

        def getresponse(self):
            return Redirect()

        def close(self):
            sent.append("closed")

    monkeypatch.setattr("kavach.telemetry.HTTPSConnection", Connection)
    exporter = LangfuseTransport("observer.example.invalid", "PUBLIC-FIXTURE", "SECRET-FIXTURE")
    assert not exporter(b"{}")
    assert sent == ["/api/public/otel/v1/traces", "closed"]


def test_v350_timer_precision_preserves_real_interval_without_float_tail():
    measured = 3244.3900000000003
    wire = Observation(
        new_lifecycle(), "underwriting", "review_apply", "reconciliation", "ok",
        duration_ms=measured, measures=(("human_wait_ms", measured),),
    ).wire()
    assert b"9000000000" not in wire
    item = json.loads(wire)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert int(item["endTimeUnixNano"]) - int(item["startTimeUnixNano"]) == 3244390000
    times = {a["key"]: a["value"]["doubleValue"] for a in item["attributes"]
             if a["key"] in {"kavach.active_ms", "kavach.human_wait_ms"}}
    assert times == {"kavach.active_ms": 3244.39, "kavach.human_wait_ms": 3244.39}
