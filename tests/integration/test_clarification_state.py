import pytest

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.evaluation import PROFILE
from insurance_poc.rag.requirements import SearchRequirements

CONFLICT = "Find policies with term greater than 30 years and less than 20 years"


def test_reported_two_turn_duration_conflict(onboard):
    first = onboard(CONFLICT)
    second = onboard("pure_term")
    assert "greater than 30 years" in first.text and "less than 20 years" in first.text
    assert "pure-term" in second.text and "duration" in second.text
    assert first.policy_ids == second.policy_ids == ()
    assert first.user_display_text == CONFLICT and second.user_display_text == "pure_term"


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_resolve_reported_conflict(config, backend, monkeypatch):
    config.vector_store.provider = backend
    app = initialize_application(config, offline=True)
    try:
        sid = app.create_session()

        def turn(text):
            return app.process_message(Message(session_id=sid, text=text))

        turn(PROFILE)
        retriever = app.orchestrator.retriever
        search = retriever.search
        calls = []

        def record(requirements):
            calls.append(requirements)
            return search(requirements)

        monkeypatch.setattr(retriever, "search", record)
        turn(CONFLICT)
        turn("pure_term")
        assert not calls
        reply = turn("Between 20 and 40 years inclusive.")
        assert reply.policy_ids
        assert len(calls) == 1
        filters = {(f.field, f.operator, f.value) for f in calls[0].filters()}
        assert {
            ("policy_type", "eq", "pure_term"),
            ("term_years", "gte", 20),
            ("term_years", "lte", 40),
        } <= filters
    finally:
        app.close_application()


@pytest.mark.parametrize(
    ("criteria", "field", "label"),
    [
        ("term > 25 years and < 25 years", "term_years", "duration"),
        ("term >= 25 years and < 25 years", "term_years", "duration"),
        ("term > 25 years and <= 26 years and exactly 25 years", "term_years", "duration"),
        ("term exactly 25 years and exactly 30 years", "term_years", "duration"),
        ("term > 120 years", "term_years", "duration"),
        ("coverage exactly 1 crore and exactly 2 crore", "sum_assured_inr", "coverage"),
        ("coverage > 2 crore and < 1 crore", "sum_assured_inr", "coverage"),
        ("grace period > 30 days and <= 30 days", "grace_days", "grace period"),
        ("free-look period > 30 days and <= 15 days", "freelook_days", "free-look period"),
        (
            "waiting period exactly 30 days and exactly 60 days",
            "waiting_period_days",
            "waiting period",
        ),
        ("waiting period < 0 days", "waiting_period_days", "waiting period"),
        ("waiting period > 30", "waiting_period_days", "waiting period"),
        ("term 20 to 25 years", "term_years", "duration"),
        ("waiting period greater than 20 years", "waiting_period_days", "waiting period"),
    ],
)
def test_targeted_conflict_by_field(app, onboard, monkeypatch, criteria, field, label):
    def unexpected(_):
        pytest.fail("Unresolved requirements reached retrieval")

    monkeypatch.setattr(app.orchestrator.retriever, "search", unexpected)
    reply = onboard("Find policies with " + criteria)
    assert "Please clarify" in reply.text and label in reply.text
    assert not reply.policy_ids
    assert app.session.clarification.issues[0].field == field
    assert app.session.requirements is None


def test_schema_rejects_impossible_integer_comparisons():
    with pytest.raises(ValueError, match="contradictory"):
        SearchRequirements(term=120, term_operator="gt")
    with pytest.raises(ValueError, match="contradictory"):
        SearchRequirements(waiting_period_days=0, waiting_period_days_operator="lt")


@pytest.mark.parametrize("kind", ["pure_term", "pure term", "term insurance"])
def test_short_policy_type_and_boundary_edit(app, onboard, kind):
    conflict = "Find Silverline Shield Insurance policies with term greater than 30 years and less than 20 years"
    onboard(conflict)
    onboard("I have been working here for 25 years")
    assert app.session.clarification.issues[0].field == "term_years"
    assert "pure-term" in onboard(kind).text
    assert not onboard("change the maximum to 25 years").policy_ids
    assert app.session.clarification.valid.insurer_code == "SSI"
    reply = onboard("change the maximum to 40 years")
    assert reply.policy_ids == ("SSI-PURE-102",)
    assert app.session.clarification is None
    assert {
        (f.operator, f.value) for f in app.session.requirements.filters() if f.field == "term_years"
    } == {("gt", 30), ("lte", 40)}


def test_multiple_conflicts_and_valid_no_match(app, onboard):
    onset = "Find pure term policies with term > 30 years and < 20 years and coverage > 2 crore and < 1 crore"
    reply = onboard(onset)
    assert "duration" in reply.text and "coverage" in reply.text
    reply = onboard("exactly 25 years")
    assert "coverage" in reply.text and "duration" not in reply.text
    assert not reply.policy_ids
    assert app.session.clarification.valid.term == 25
    reply = onboard("greater than 99 crore")
    assert "No matching policies" in reply.text
    assert app.session.clarification is None
    assert app.session.requirements.policy_type == "pure_term"


def test_known_unit_ambiguity_preserves_other_requirements(app, onboard):
    reply = onboard(
        "Find Silverline Shield Insurance with term at least 20 years "
        "and waiting period greater than 20 years"
    )
    assert "waiting period" in reply.text
    assert app.session.clarification.valid.term == 20
    assert app.session.clarification.valid.insurer_code == "SSI"
    reply = onboard("at most 45 days")
    assert set(reply.policy_ids) == {"SSI-ENDO-101", "SSI-ULIP-106"}
    assert app.session.clarification is None


@pytest.mark.parametrize(
    ("condition", "ids"),
    [
        ("term >= 25 years and <= 25 years", {"SSI-ENDO-101", "SSI-WHOL-105"}),
        ("term > 24 years and <= 25 years", {"SSI-ENDO-101", "SSI-WHOL-105"}),
    ],
)
def test_inclusive_and_mixed_integer_boundaries_are_satisfiable(app, onboard, condition, ids):
    assert set(onboard("Find Silverline Shield Insurance with " + condition).policy_ids) == ids
    assert app.session.clarification is None


@pytest.mark.parametrize("command", ["reset", "new chat", "cancel clarification"])
def test_discarding_pending_search_leaves_no_draft(app, onboard, command):
    onboard(CONFLICT)
    assert app.session.clarification
    onboard(command)
    assert app.session.clarification is None
    assert app.session.requirements is None


def test_explicit_new_search_uses_only_new_criteria(app, onboard):
    onboard("Find Acacia Life Insurance pure term policies with term > 30 years and < 20 years")
    reply = onboard(
        "New search for Silverline Shield Insurance whole life with term exactly 25 years"
    )
    assert reply.policy_ids == ("SSI-WHOL-105",)
    assert app.session.clarification is None


def test_restart_saves_only_confirmed_preferences(config):
    def open_onboarded():
        app = initialize_application(config, offline=True)
        sid = app.create_session()
        app.process_message(Message(session_id=sid, text=PROFILE))
        return app, sid

    app, sid = open_onboarded()
    try:

        def first(text):
            return app.process_message(Message(session_id=sid, text=text))

        assert first("Find Silverline Shield Insurance whole life exactly 25 years").policy_ids
        first(CONFLICT)
        first("pure_term")
        assert app.session.clarification.valid.policy_type == "pure_term"
        assert app.session.turns == 1
        assert app.end_session(sid)
    finally:
        app.close_application()
    app, sid = open_onboarded()
    try:
        for text in ("resume", "confirm resume"):
            app.process_message(Message(session_id=sid, text=text))
        assert app.session.clarification is None
        assert app.session.requirements.policy_type == "whole_life"
        assert app.session.requirements.term == 25
    finally:
        app.close_application()
