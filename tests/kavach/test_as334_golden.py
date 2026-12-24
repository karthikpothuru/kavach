"""Corrective oracles for quotation capability, inputs and workflow ownership."""

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from kavach.controller import Controller
from kavach.domain import State
from kavach.needs import Preferences
from kavach.repository import unique_id
from test_as7_servicing import issued
from test_v31_onboarding import PROFILE, ask, event, register
from test_v31_selection import prepare_approval, send


A = "NTL-PURE-106"
B = "CGF-PURE-105"
NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)
SEARCH = "Show pure term policies for 30 years"


@pytest.fixture
def app(tmp_path):
    controller = Controller(tmp_path, clock=lambda: NOW)
    try:
        yield controller
    finally:
        controller.close()


def onboard(app, dob=None):
    thread, token = app.new_chat()
    register(app, token, thread, PROFILE | {"dob": dob or PROFILE["dob"]})
    return token, thread


def offer(reply, product_id):
    return next(row for row in reply.component.products if row["doc_id"] == product_id)


def select_quote(app, token, thread, product_id):
    product = app.enquiry.product(product_id)
    return event(
        app,
        token,
        thread,
        "select",
        {
            "product_id": product_id,
            "product_version": product.version,
            "request_quote": True,
        },
    )


def ledger_count(app, table):
    with app.repository.connection() as db:
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_registration_preview_can_start_quote(monkeypatch, app):
    monkeypatch.setenv("KAVACH_RUNTIME", str(app.runtime))
    token, thread = onboard(app)
    ui = AppTest.from_file(Path("src/kavach/ui.py").resolve(), default_timeout=45)
    ui.session_state["thread"], ui.session_state["token"] = thread, token
    ui.run()
    assert any(cap.value == "Additional details required" for cap in ui.caption)
    action = next(button for button in ui.button if button.label == "Get a quote · AML-PURE-109")
    action.click().run()
    assert not ui.exception and any(
        "Reply monthly or annual" in message.value for message in ui.markdown
    )
    assert ledger_count(app, "quotes") == 0
    assert app.actions.current(token, thread)["product_id"] == "AML-PURE-109"


def test_catalogue_availability_distinguishes_reported_products(app):
    token, thread = onboard(app)
    ntl = offer(ask(app, token, thread, SEARCH), A)["quote_availability"]
    assert ntl["status"] == "Additional details required"
    assert ntl["product_supports_quotation"] and ntl["configuration_rates_available"]
    assert ntl["customer_eligible"] and ntl["missing_frequency"]
    cgf = offer(ask(app, token, thread, "Show pure term policies for 10 years"), B)
    assert cgf["coverage"] == 10_000_000 and cgf["term_years"] == 10
    metadata = cgf["quote_availability"]
    assert metadata["status"] == "Additional details required" and metadata["customer_eligible"]
    assert (
        metadata["product_supports_quotation"] and metadata["configuration_rates_available"]
    )


def test_ineligible_customer_does_not_erase_product_capability(app):
    token, thread = onboard(app, "1970-12-16")
    ntl = offer(ask(app, token, thread, SEARCH), A)["quote_availability"]
    assert ntl["status"] == "Not eligible"
    assert ntl["product_supports_quotation"] and ntl["configuration_rates_available"]
    assert not ntl["customer_eligible"]
    denied = app.handle(token, thread, select_quote(app, token, thread, A))
    assert denied.component.code == "QUOTE_UNAVAILABLE"
    assert app.actions.current(token, thread) is None
    ask(app, token, thread, f"Select {A}")
    p = app.enquiry.product(A)
    result = send(
        app,
        token,
        thread,
        "quote",
        {
            "product_id": A,
            "product_version": p.version,
            "coverage": p.coverage,
            "term_years": p.term_years,
            "frequency": "annual",
        },
    )
    assert result.component.code == "QUOTE_INELIGIBLE" and ledger_count(app, "quotes") == 0


def test_every_approved_offer_quotes_at_its_verified_rate(app):
    expected = {
        A: "11000.00",
        "AML-PURE-109": "2400.00",
        "SSI-PURE-102": "48000.00",
        "VCA-PURE-110": "48000.00",
    }
    for product_id, annual in expected.items():
        token, thread = onboard(app)
        selected = app.handle(token, thread, select_quote(app, token, thread, product_id))
        assert "Reply monthly or annual" in selected.text
        quote = ask(app, token, thread, "annual").component.details["quote"]
        assert quote["installment"] == annual and quote["rate_version"] == "synthetic-rates-v1"
        assert (
            quote["rule_version"] == "synthetic-rules-v1"
            and quote["request"]["product_id"] == product_id
        )
    assert ledger_count(app, "quotes") == len(expected)


def test_unfinished_detailed_needs_do_not_hide_supported_offer(app):
    rows = app.recommender._candidates(Preferences(), 35, NOW, ())
    candidate = next(row for row in rows if row.product.doc_id == A)
    assert candidate.indicative_premium is None and candidate.available_for_purchase
    assert candidate.quote_availability.missing_frequency


def test_refinement_and_quote_keep_canonical_amounts(app):
    token, thread = onboard(app)
    ask(app, token, thread, "Show pure term policies for 30 years")
    refined = ask(app, token, thread, "at least 20 lakh")
    assert offer(refined, A)["quote_availability"]["missing_frequency"]
    reply = ask(
        app,
        token,
        thread,
        "Recommend pure term, exactly 30 years, coverage at least INR 2000000, annual, no budget limit",
    )
    row = offer(reply, A)
    assert row["quote_availability"]["status"] == "Quotation available"
    assert Decimal(row["indicative_premium"]) == Decimal("11000.00")
    assert ledger_count(app, "quotes") == 0


def test_unsupported_offer_has_read_only_details(monkeypatch, unavailable_schedule, app):
    monkeypatch.setenv("KAVACH_RUNTIME", str(app.runtime))
    token, thread = onboard(app)
    ui = AppTest.from_file(Path("src/kavach/ui.py").resolve(), default_timeout=45)
    ui.session_state["thread"], ui.session_state["token"] = thread, token
    ui.run()
    ui.chat_input[0].set_value("Show pure term policies for 10 years").run()
    assert any(panel.label == f"View policy details · {B}" for panel in ui.expander)
    assert not any(button.label == f"Get a quote · {B}" for button in ui.button)
    assert (
        app.handle(token, thread, select_quote(app, token, thread, B)).component.code
        == "QUOTE_UNAVAILABLE"
    )
    assert app.actions.current(token, thread) is None and ledger_count(app, "quotes") == 0


def test_quote_request_preserves_pending_underwriting(app):
    token, thread = onboard(app)
    prepare_approval(app, token, thread, requires_review=True)
    before = app.controls(token, thread)
    assert f"Get a quote · {A}" not in ask(app, token, thread, SEARCH).text
    assert (
        app.handle(token, thread, select_quote(app, token, thread, A)).component.code
        == "QUOTE_STATE"
    )
    other = app.handle(token, thread, select_quote(app, token, thread, "AML-PURE-109"))
    assert other.component.code == "REPLACEMENT_CONFIRMATION_REQUIRED"
    assert app.controls(token, thread) == before and ledger_count(app, "quotes") == 1


def test_quote_follow_up_recovers_and_deduplicates(tmp_path):
    initial = Controller(tmp_path, clock=lambda: NOW)
    try:
        token, thread = onboard(initial)
        assert "Reply monthly or annual" in ask(initial, token, thread, f"Get a quote for {A}").text
    finally:
        initial.close()
    restored = Controller(tmp_path, clock=lambda: NOW)
    try:
        raw = {"kind": "text", "event_id": unique_id(), "text": "monthly"}
        quote = restored.handle(token, thread, raw)
        assert restored.handle(token, thread, raw) == quote
        assert quote.component.details["quote"]["installment"] == "916.67"
        assert ledger_count(restored, "quotes") == 1
        assert ask(restored, token, thread, "annual").component.kind != "QUOTATION_CARD"
    finally:
        restored.close()


def test_second_journey_quote_preserves_issued_policy(app):
    original, token, policy_id = issued(app)
    before = app.issuance.certificate(token, original, policy_id)
    view = app.actions.current(token, original)
    response = ask(app, token, original, SEARCH)
    assert (
        response.thread_id != original
        and offer(response, A)["quote_availability"]["missing_frequency"]
    )
    thread = response.thread_id
    app.handle(token, thread, select_quote(app, token, thread, A))
    quote = ask(app, token, thread, "monthly").component.details["quote"]
    assert quote["installment"] == "916.67"
    assert app.actions.current(token, thread)["status"] == State.QUOTATION_READY
    assert app.issuance.certificate(token, original, policy_id) == before
    assert app.actions.current(token, original) == view
    assert ledger_count(app, "policies") == ledger_count(app, "payments") == 1

