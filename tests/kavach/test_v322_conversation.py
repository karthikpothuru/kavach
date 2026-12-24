"""Golden conversations for the v3.2.2 maintenance report."""

import pytest
from streamlit.testing.v1 import AppTest

from kavach.controller import Controller
from kavach.routing import Intent, classify
from test_chat import register_ui
from test_v31_onboarding import PROFILE, ask, register
from test_v31_selection import prepare_approval


@pytest.fixture
def customer(tmp_path, native_only):
    app = Controller(tmp_path)
    thread, token = app.new_chat()
    register(app, token, thread)
    try:
        yield app, token, thread
    finally:
        app.close()


@pytest.mark.parametrize(
    "text,kind,minimum,maximum,term",
    [
        pytest.param("ulip with 1 crore plan", "ulip", 10_000_000, None, None, id="CX-G01"),
        pytest.param("term insurance 50 lakhs", "pure_term", 5_000_000, None, None, id="CX-G02"),
        pytest.param("health insurance for my family", "health_indemnity", None, None, None, id="CX-G03"),
        pytest.param("I want life coverage for 30 years", None, None, None, 30, id="CX-G04"),
        pytest.param("ULIP with exactly 1cr", "ulip", 10_000_000, 10_000_000, None, id="CX-G05"),
        pytest.param("endowment with up to 50 lacs", "endowment", None, 5_000_000, None, id="CX-G06"),
        pytest.param("ULIP with around 1 crore", "ulip", 9_000_000, 11_000_000, None, id="CX-G07"),
    ],
)
def test_stated_catalogue_constraints(customer, text, kind, minimum, maximum, term):
    app, token, thread = customer
    reply = ask(app, token, thread, text)
    assert reply.agent_id == "enquiry"
    assert classify(text) == Intent.POLICY_SEARCH
    requirements = app.enquiry.context(thread).requirements
    assert (requirements.policy_type, requirements.min_coverage, requirements.max_coverage, requirements.term) == (
        kind, minimum, maximum, term
    )
    assert app.controls(token, thread)["workflow"] is None
    candidates = [app.enquiry.policy_documents[row.doc_id] for row in reply.citations]
    assert all(
        predicate.matches(document)
        for document in candidates
        for predicate in requirements.filters(documents=app.enquiry.policy_documents)
    )
    if kind == "ulip":
        assert candidates and not any(row["available_for_purchase"] for row in reply.component.products)
    assert any(
        row.node_id == "retrieve" and row.attributes.get("min_coverage") == minimum
        for row in app.trace_history(token, thread)
    )


def test_cx_g08_catalogue_context_compare_edit_and_reset(customer):
    app, token, thread = customer
    first = ask(app, token, thread, "ulip with 1 crore plan")
    comparison = ask(app, token, thread, "compare the first two policies")
    assert [item.doc_id for item in comparison.citations] == [item.doc_id for item in first.citations[:2]]
    increased = ask(app, token, thread, "increase coverage to 2 crore")
    assert increased.citations
    assert app.enquiry.context(thread).requirements.min_coverage == 20_000_000
    assert all(row["coverage"] >= 20_000_000 for row in increased.component.products)
    ask(app, token, thread, "new search for health insurance")
    criteria = app.enquiry.context(thread).requirements
    assert criteria.policy_type == "health_indemnity" and criteria.min_coverage is None


def test_cx_g09_unselected_and_enquiry_only_quote(customer):
    app, token, thread = customer
    first = ask(app, token, thread, "ulip with 1 crore plan")
    assert len(first.citations) > 1
    response = ask(app, token, thread, "quote request")
    assert "Select a policy" in response.text and first.citations[0].doc_id in response.text
    ask(app, token, thread, f"Select {first.citations[0].doc_id}")
    reply = ask(app, token, thread, "quote request")
    assert reply.component.kind == "TEXT" and "annual contribution" in reply.text
    view = app.controls(token, thread)
    assert not view["can_purchase"] and view["quote_options"]["illustration"]
    with app.repository.read() as database:
        assert database.execute("SELECT count(*) FROM quotes").fetchone()[0] == 0


def test_cx_g10_quote_only_missing_frequency_replay_and_fixed_cover(customer):
    app, token, thread = customer
    ask(app, token, thread, "Select NTL-PURE-106")
    reply = ask(app, token, thread, "quote request")
    assert "monthly or annual" in reply.text and "NTL-PURE-106" in reply.text
    event = {"kind": "text", "event_id": "monthly-quote", "text": "monthly"}
    quote = app.handle(token, thread, event)
    assert quote.component.kind == "QUOTATION_CARD"
    assert quote.component.details["quote"]["installment"] == "916.67"
    assert app.handle(token, thread, event) == quote
    repeat = ask(app, token, thread, "quote request")
    assert repeat.component.details["quote"]["id"] == quote.component.details["quote"]["id"]
    denied = ask(app, token, thread, "quote exactly 2 crore")
    assert "fixed term and coverage" in denied.text
    with app.repository.read() as database:
        assert database.execute("SELECT count(*) FROM quotes").fetchone()[0] == 1
        assert database.execute("SELECT count(*) FROM payments").fetchone()[0] == 0


def test_cx_g11_profile_preview_and_active_preferences(customer):
    app, token, thread = customer
    enquiry = ask(app, token, thread, "term insurance 50 lakhs")
    assert enquiry.citations
    preview = ask(app, token, thread, "show me plans suitable for my profile")
    assert preview.component.kind == "RECOMMENDATIONS" and preview.citations
    assert "preliminary" in preview.text.lower() and len(preview.citations) <= 5
    assert all(row["coverage"] >= 5_000_000 for row in preview.component.products)
    assert all(row["term_years"] <= 50 for row in preview.component.products)
    assert all(row["reasons"] for row in preview.component.products)
    compare = ask(app, token, thread, "compare the first two policies")
    assert [item.doc_id for item in compare.citations] == [item.doc_id for item in preview.citations[:2]]
    other, secret = app.new_chat()
    register(app, secret, other, PROFILE | {"dob": "1941-12-16"})
    old = ask(app, secret, other, "recommend suitable insurance policies")
    assert old.component.kind == "RECOMMENDATIONS"
    assert all(row["policy_type"] != "pure_term" for row in old.component.products)


def test_cx_g12_pending_review_and_read_only_enquiry(customer):
    app, token, thread = customer
    prepare_approval(app, token, thread, requires_review=True)
    before = app.controls(token, thread)
    assert before["gate"]["gate"] == "REVIEW"
    assert ask(app, token, thread, "ulip with 1 crore plan").citations
    reply = ask(app, token, thread, "quote request")
    assert "proposal or purchase in progress" in reply.text
    assert app.controls(token, thread) == before
    with app.repository.read() as database:
        assert database.execute("SELECT count(*) FROM review_decisions").fetchone()[0] == 0
        assert database.execute("SELECT count(*) FROM payments").fetchone()[0] == 0


def test_cx_g13_catalogue_budget_keeps_strict_filters_and_normalizes_indian_units(customer):
    app, token, thread = customer
    result = ask(app, token, thread, "term insurance 50 lacs, budget under INR 1000 monthly")
    assert result.component.kind == "RECOMMENDATIONS"
    assert result.citations and [row["doc_id"] for row in result.component.products] == ["NTL-PURE-106"]
    prefs = app.needs.latest(token, thread).preferences
    assert prefs.budget == 1000 and prefs.budget_rule == "lt" and prefs.frequency == "monthly"
    assert prefs.requirements.min_coverage == 5_000_000


def test_cx_g14_soft_coverage_target_does_not_remove_a_current_hard_maximum(customer):
    app, token, thread = customer
    ask(app, token, thread, "Recommend pure term, coverage around 50 lac and at most 45 lakhs, monthly, for 30 years, no budget limit")
    criteria = app.needs.latest(token, thread).preferences
    assert criteria.coverage_target == 5_000_000
    assert criteria.requirements.max_coverage == 4_500_000


def test_cx_g15_streamlit_shorthand_and_inline_quote(tmp_path, monkeypatch, native_only):
    monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path))
    ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45).run()
    register_ui(ui)
    for text in ("ulip with 1 crore plan", "quote request"):
        ui.chat_input[0].set_value(text).run()
        assert not ui.exception
    assert any("Select a policy" in message.value for message in ui.markdown)
    assert any(
        "Illustrative quote only. Online purchase unavailable." == caption.value
        for caption in ui.caption
    )
    for text in ("Select NTL-PURE-106", "quote request", "monthly"):
        ui.chat_input[0].set_value(text).run()
        assert not ui.exception
    assert any("Illustrative quote for NTL-PURE-106" in message.value for message in ui.markdown)
    assert any("916.67 per monthly" in message.value for message in ui.markdown)
    assert not any(button.label == "Authorize mock purchase" for button in ui.button)
    ui.run()
    assert sum("Illustrative quote for NTL-PURE-106" in item.value for item in ui.markdown) == 1


def test_cx_g16_guided_recommendation_reuses_catalogue_scope_without_crossing_product_types(customer):
    app, token, thread = customer
    ask(app, token, thread, "term insurance 50 lakhs")
    guided = ask(app, token, thread, "Recommend pure term policies for exactly 30 years")
    assert guided.component.kind == "NEEDS_ASSESSMENT"
    assert "sum assured" not in guided.text and "premium budget" in guided.text
    changed = ask(app, token, thread, "Recommend ULIP")
    assert changed.component.kind == "NEEDS_ASSESSMENT"
    assert "sum assured" in changed.text and "policy term" in changed.text
