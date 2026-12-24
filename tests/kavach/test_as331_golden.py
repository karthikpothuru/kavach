"""Corrective golden oracles using isolated business, conversation and checkpoint stores."""

import pytest
from streamlit.testing.v1 import AppTest

from kavach.controller import Controller
from kavach.domain import BusinessError
from test_chat import register_ui
from test_v31_onboarding import PROFILE, ask, event, register


@pytest.fixture
def customer(tmp_path):
    app = Controller(tmp_path)
    thread, token = app.new_chat()
    try:
        yield app, token, thread
    finally:
        app.close()


def recommendations(reply, *, category=None):
    card = reply.component
    assert card.kind == "RECOMMENDATIONS" and 1 <= len(card.products) <= 5
    assert [row["doc_id"] for row in card.products] == [item.doc_id for item in reply.citations]
    assert {row["uin"] for row in card.products} == {item.uin for item in reply.citations}
    if category:
        assert all(row["policy_type"] == category for row in card.products)
    return card.products


def test_as331_g01_registration_preview_uses_owned_profile(customer):
    app, token, thread = customer
    registered = app.handle(token, thread, event(app, token, thread, "profile", PROFILE))
    assert registered.text == "Customer profile registered successfully."
    assert not registered.human_input
    preview = registered.recommendation_preview
    assert 1 <= len(preview.products) <= 5
    assert [row["doc_id"] for row in preview.products] == [
        item.doc_id for item in registered.citations
    ]
    assert all(row["indicative_premium"] is None for row in preview.products)
    assert app.needs.latest(token, thread) is None
    assert app.actions.current(token, thread) is None


def test_as331_g02_profile_phrases_work_without_type(customer):
    app, token, thread = customer
    register(app, token, thread)
    for query in (
        "please share policy based on my profile",
        "Recommend suitable policies for me.",
        "Show eligible insurance plans",
    ):
        reply = ask(app, token, thread, query)
        recommendations(reply)
        assert app.needs.latest(token, thread).preferences.preliminary
        assert app.needs.latest(token, thread).preferences.requirements.policy_type is None


def test_as331_g03_short_choices_resolve_saved_insurance_type_prompt(customer):
    app, token, thread = customer
    register(app, token, thread)
    variants = {
        "ULIP": "ulip",
        "term": "pure_term",
        "health": "health_indemnity",
        "endowment": "endowment",
    }
    for shorthand, category in variants.items():
        prompt = ask(
            app, token, thread, "Recommend ULIP or pure term with coverage at least INR 100000"
        )
        assert prompt.component.kind == "NEEDS_ASSESSMENT" and "Which type" in prompt.text
        assert app.needs.latest(token, thread).preferences.awaiting_policy_type
        chosen = ask(app, token, thread, shorthand)
        assert all(row["coverage"] >= 100_000 for row in recommendations(chosen, category=category))
        assert not app.needs.latest(token, thread).preferences.awaiting_policy_type


def test_as331_g04_explicit_ulip_is_grounded_and_requires_contribution(customer):
    app, token, thread = customer
    register(app, token, thread)
    matches = recommendations(ask(app, token, thread, "Find ULIP policies"), category="ulip")
    assert all(
        row["available_for_purchase"] and row["indicative_premium"] is None and row["quote_availability"]["status"] == "Additional details required" for row in matches
    )
    product = app.enquiry.product(matches[0]["doc_id"])
    assert matches[0]["term_years"] == product.term_years
    assert matches[0]["coverage"] == product.coverage


def test_as331_g05_no_eligible_returns_grounded_alternatives(customer):
    app, token, thread = customer
    register(app, token, thread, PROFILE | {"dob": "1945-12-16"})
    reply = ask(app, token, thread, "term")
    assert reply.component.kind == "RECOMMENDATIONS"
    assert not reply.component.products and not reply.citations
    assert (
        "No catalogue policy matches" in reply.text and "Try another insurance type" in reply.text
    )
    assert not reply.allowed_actions


def test_as331_g06_category_switch_preserves_constraints_and_isolation(customer):
    app, token, thread = customer
    register(app, token, thread)
    recommendations(ask(app, token, thread, "ULIP"), category="ulip")
    recommendations(ask(app, token, thread, "Coverage at least INR 1000000"), category="ulip")
    health = recommendations(ask(app, token, thread, "health"), category="health_indemnity")
    assert all(item["coverage"] >= 1_000_000 for item in health)
    stranger, other = app.new_chat()
    register(app, other, stranger)
    assert app.needs.latest(other, stranger) is None
    with pytest.raises(BusinessError):
        app.needs.latest(other, thread)


def test_as331_g07_restart_recovers_pending_category_and_constraints(tmp_path):
    app = Controller(tmp_path)
    thread, token = app.new_chat()
    try:
        register(app, token, thread)
        reply = ask(
            app,
            token,
            thread,
            "Recommend term life or endowment with coverage at least INR 1000000",
        )
        assert reply.component.kind == "NEEDS_ASSESSMENT"
        snapshot = app.needs.latest(token, thread)
        assert snapshot.preferences.awaiting_policy_type
    finally:
        app.close()
    resumed = Controller(tmp_path)
    try:
        assert resumed.needs.latest(token, thread) == snapshot
        matches = recommendations(ask(resumed, token, thread, "endowment"), category="endowment")
        assert all(row["coverage"] >= 1_000_000 for row in matches)
        assert not resumed.actions.current(token, thread)
    finally:
        resumed.close()


def test_as331_g08_registration_event_rerun_and_resume_do_not_duplicate(tmp_path, monkeypatch):
    monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path))
    ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45).run()
    register_ui(ui)
    thread, token = ui.session_state["thread"], ui.session_state["token"]
    for _ in range(2):
        assert (
            sum(
                str(row.value).startswith("Preliminary matches based on your profile")
                for row in ui.markdown
            )
            == 1
        )
        assert not any(row.value == "Complete the available form below." for row in ui.caption)
        ui.run()
    app = Controller(tmp_path)
    try:
        history = app.chat.history(token, thread)
        assert len(history) == 1 and history[0].response["recommendation_preview"]["products"]
        raw = event(app, token, thread, "profile", PROFILE)
        raw["command"]["id"] = history[0].event_id
        replay = app.handle(token, thread, raw)
        assert replay.recommendation_preview and len(app.chat.history(token, thread)) == 1
        assert (
            sum(row.node_id == "registration_preview" for row in app.trace_history(token, thread))
            == 1
        )
    finally:
        app.close()
