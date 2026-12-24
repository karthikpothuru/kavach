"""Corrective goldens for stage-independent intent and transaction boundaries."""

import pytest

from kavach.controller import Controller
from kavach.domain import State
from kavach.repository import unique_id
from kavach.review_store import ReviewStore
from kavach.routing import Intent, classify
from scripts.smoke_as333_stage_routing import ELIGIBLE, NO_MATCH, PARTIAL
from test_as7_servicing import issued
from test_v31_onboarding import ask, event, register
from test_v31_selection import approve, prepare_approval, send

SEARCH = "Show pure term insurance policies for 30 years."
RECOMMEND = "Recommend suitable policies for me."
COMPARE = "Compare NTL-PURE-106 and AML-PURE-109"
TABLES = (
    "workflows",
    "quotes",
    "proposal_versions",
    "underwriting",
    "review_requests",
    "review_decisions",
    "review_intents",
    "review_responses",
    "approvals",
    "payments",
    "policies",
    "certificates",
)


@pytest.fixture
def app(tmp_path):
    controller = Controller(tmp_path)
    try:
        yield controller
    finally:
        controller.close()


def profile(app):
    thread, token = app.new_chat()
    register(app, token, thread)
    return token, thread


def advance(app, token, thread, action):
    return approve(app, token, thread, app.controls(token, thread)["gate"], action, unique_id())


def snapshot(app, token, thread):
    with app.repository.connection() as db:
        business = {
            table: [tuple(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid")]
            for table in TABLES
        }
    checkpoints = {
        table: app.graphs.connection.execute(
            f"SELECT * FROM {table} WHERE thread_id=? ORDER BY rowid", (thread,)
        ).fetchall()
        for table in ("checkpoints", "writes")
    }
    return business, checkpoints, app.controls(token, thread).get("gate")


def requirements(app, token, thread):
    return app.chat.summary(token, thread, "enquiry", app.enquiry.version).content["requirements"]


def replacement(app, token, thread, *, confirmed=True):
    alternative = app.enquiry.product("AML-PURE-109")
    return event(
        app,
        token,
        thread,
        "select",
        {
            "product_id": alternative.doc_id,
            "product_version": alternative.version,
            "replace_confirmed": confirmed,
        },
    )


@pytest.mark.parametrize(
    "stage",
    (
        "registration",
        "enquiry",
        "proposal",
        "underwriting",
        "proposal_approval",
        "consent",
        "payment_authorization",
        "issued",
    ),
)
def test_stage_matrix(app, stage):
    if stage == "issued":
        thread, token, policy = issued(app)
    elif stage == "registration":
        thread, token = app.new_chat()
    else:
        token, thread = profile(app)
        if stage != "enquiry":
            prepare_approval(app, token, thread, requires_review=stage == "underwriting")
        if stage == "proposal":
            advance(app, token, thread, "modify")
        if stage in {"consent", "payment_authorization"}:
            advance(app, token, thread, "approve")
        if stage == "payment_authorization":
            advance(app, token, thread, "accept")
    expected_state = {
        "registration": None,
        "enquiry": None,
        "proposal": State.PROPOSAL_DRAFT,
        "underwriting": State.REVIEW_PENDING,
        "proposal_approval": State.PROPOSAL_APPROVAL_PENDING,
        "consent": State.CONSENT_PENDING,
        "payment_authorization": State.PURCHASE_CONFIRMATION_PENDING,
        "issued": State.ISSUED,
    }[stage]
    view = app.actions.current(token, thread)
    assert (view["status"] if view else None) == expected_state
    before = snapshot(app, token, thread)
    if stage == "registration":
        for prompt in (SEARCH, RECOMMEND, COMPARE, "exactly 30 years", "Approve"):
            assert ask(app, token, thread, prompt).component.code == "REGISTRATION_REQUIRED"
    else:
        if stage == "issued":
            assert policy in ask(app, token, thread, "What is my policy number?").text
            assert not ask(app, token, thread, "Approve").allowed_actions
        search = ask(app, token, thread, SEARCH)
        assert search.component.kind == "POLICY_CARDS"
        target = search.thread_id
        assert (target != thread) == (stage == "issued")
        assert ask(app, token, target, "at least 20 lakh").agent_id == "enquiry"
        assert requirements(app, token, target)["term"] == 30
        assert requirements(app, token, target)["min_coverage"] == 2_000_000
        recommendation = ask(app, token, target, RECOMMEND)
        assert recommendation.component.kind == "RECOMMENDATIONS" and recommendation.citations
        assert ask(app, token, target, COMPARE).component.kind == "COMPARISON_TABLE"
        for command in ("Approve", "Pay now", "Cancel my proposal", "Check underwriting status"):
            answer = ask(app, token, target, command)
            assert answer.agent_id == "supervisor" and not answer.allowed_actions
    assert snapshot(app, token, thread) == before


def test_reported_eligible_search_uses_both_constraints(app):
    token, thread = profile(app)
    assert classify(ELIGIBLE) == Intent.POLICY_SEARCH
    response = ask(app, token, thread, ELIGIBLE)
    assert response.agent_id == "enquiry" and NO_MATCH in response.text
    req = requirements(app, token, thread)
    assert (req["policy_type"], req["term"], req["min_coverage"]) == ("pure_term", 20, 2_000_000)


def test_reported_partial_search_bypasses_pending_needs(app):
    token, thread = profile(app)
    assert (
        ask(app, token, thread, "Recommend pure term policies").component.kind == "NEEDS_ASSESSMENT"
    )
    previous = app.needs.latest(token, thread)
    assert NO_MATCH in ask(app, token, thread, PARTIAL).text
    assert requirements(app, token, thread)["term"] == 20
    assert app.needs.latest(token, thread) == previous


def test_partial_catalogue_has_actual_matches_without_quote_fields(app):
    token, thread = profile(app)
    reply = ask(app, token, thread, SEARCH)
    assert reply.component.kind == "POLICY_CARDS"
    assert all(
        row["term_years"] == 30 and row["policy_type"] == "pure_term"
        for row in reply.component.products
    )
    assert app.needs.latest(token, thread) is None


def test_interleaved_catalogue_fragments_keep_prior_constraints(app):
    token, thread = profile(app)
    ask(app, token, thread, "Recommend pure term policies")
    ask(app, token, thread, PARTIAL)
    ask(app, token, thread, "at least 20 lakh")
    assert ask(app, token, thread, "exactly 30 years").component.kind == "POLICY_CARDS"
    req = requirements(app, token, thread)
    assert (req["policy_type"], req["term"], req["min_coverage"]) == ("pure_term", 30, 2_000_000)


def test_active_review_and_discovery_recover_after_controller_restart(tmp_path):
    first = Controller(tmp_path)
    try:
        token, thread = profile(first)
        prepare_approval(first, token, thread, requires_review=True)
        ask(first, token, thread, "Recommend pure term policies")
        ask(first, token, thread, ELIGIBLE)
        before = snapshot(first, token, thread)
    finally:
        first.close()
    restored = Controller(tmp_path)
    try:
        assert ask(restored, token, thread, "exactly 30 years").component.kind == "POLICY_CARDS"
        assert requirements(restored, token, thread)["min_coverage"] == 2_000_000
        assert snapshot(restored, token, thread) == before
    finally:
        restored.close()


def test_comparison_does_not_consume_catalogue_clarification(app):
    token, thread = profile(app)
    ask(app, token, thread, "Show pure term policies for exactly 20 years and exactly 30 years")
    draft = app.enquiry.context(thread).clarification
    assert draft
    assert ask(app, token, thread, COMPARE).component.kind == "COMPARISON_TABLE"
    assert app.enquiry.context(thread).clarification == draft


def test_natural_selection_requires_current_replacement_confirmation(app):
    token, thread = profile(app)
    prepare_approval(app, token, thread, requires_review=True)
    before = snapshot(app, token, thread)
    assert (
        ask(app, token, thread, "Switch to AML-PURE-109").component.code
        == "REPLACEMENT_CONFIRMATION_REQUIRED"
    )
    assert (
        app.handle(token, thread, replacement(app, token, thread, confirmed=False)).component.code
        == "REPLACEMENT_CONFIRMATION_REQUIRED"
    )
    assert snapshot(app, token, thread) == before


def test_confirmed_replacement_invalidates_prior_review_and_quote(app):
    token, thread = profile(app)
    gate = prepare_approval(app, token, thread, requires_review=True)
    quote = app.controls(token, thread)["quote_id"]
    reply = app.handle(token, thread, replacement(app, token, thread))
    assert reply.component.workflow["status"] == State.PROFILE_PENDING
    assert reply.component.workflow["workflow_id"] != gate["workflow_id"]
    assert reply.component.workflow["proposal_version"] == 0
    view = app.controls(token, thread)
    assert "gate" not in view and "quote_id" not in view
    with app.repository.connection() as db:
        row = db.execute(
            "SELECT status FROM workflows WHERE id=?", (gate["workflow_id"],)
        ).fetchone()
        assert row["status"] == State.CANCELLED
        assert db.execute("SELECT id FROM quotes WHERE id=?", (quote,)).fetchone()
        review = db.execute(
            "SELECT id FROM review_requests WHERE workflow_id=?", (gate["workflow_id"],)
        ).fetchone()
        assert ReviewStore(app.repository).get(db, review["id"])["status"] == "cancelled"


def test_stale_replacement_cannot_act_on_next_gate(app):
    token, thread = profile(app)
    prepare_approval(app, token, thread)
    old = replacement(app, token, thread)
    advance(app, token, thread, "approve")
    before = snapshot(app, token, thread)
    assert app.handle(token, thread, old).component.code == "STALE_STATE"
    assert snapshot(app, token, thread) == before


def test_unresolved_payment_allows_search_but_locks_replacement(app):
    token, thread = profile(app)
    prepare_approval(app, token, thread)
    for action in ("approve", "accept", "authorize"):
        advance(app, token, thread, action)
    assert (
        send(app, token, thread, "payment", {"mode": "TIMEOUT_AFTER_COMMIT"}).component.details[
            "payment_status"
        ]
        == "UNKNOWN"
    )
    before = snapshot(app, token, thread)
    assert ask(app, token, thread, SEARCH).component.kind == "POLICY_CARDS"
    assert (
        app.handle(token, thread, replacement(app, token, thread)).component.code
        == "SELECTION_LOCKED"
    )
    assert send(app, token, thread, "cancel").component.code == "ILLEGAL_TRANSITION"
    assert snapshot(app, token, thread) == before


def test_transaction_words_never_resume_hitl(app):
    token, thread = profile(app)
    prepare_approval(app, token, thread)
    before = snapshot(app, token, thread)
    for text in ("Approve", "Authorize payment", "Resume my workflow", "Submit for underwriting"):
        response = ask(app, token, thread, text)
        assert not response.allowed_actions and response.agent_id == "supervisor"
    assert snapshot(app, token, thread) == before


def test_mismatched_replacement_proposal_version_is_rejected(app):
    token, thread = profile(app)
    prepare_approval(app, token, thread)
    before = snapshot(app, token, thread)
    raw = replacement(app, token, thread)
    raw["command"]["proposal_version"] = 0
    assert app.handle(token, thread, raw).component.code == "REPLACEMENT_CONFIRMATION_REQUIRED"
    assert snapshot(app, token, thread) == before
