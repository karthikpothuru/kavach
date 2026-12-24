from decimal import Decimal

from kavach.controller import Controller
from kavach.domain import Frequency
from test_v31_onboarding import PROFILE, ask, event, register


def test_needs_ask_only_for_missing_preferences_then_resume(tmp_path):
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        customer = register(app, token, thread)
        response = ask(app, token, thread, "Recommend pure term policies for exactly 30 years")
        assert response.component.kind == "NEEDS_ASSESSMENT"
        assert "sum assured" in response.text
        assert "insurance objective" not in response.text and "policy term" not in response.text
        response = ask(
            app, token, thread, "Coverage at least INR 5,000,000 and budget under INR 1000 monthly"
        )
        assert response.component.kind == "RECOMMENDATIONS"
        snapshot = app.needs.latest(token, thread)
        assert snapshot.version == 2
        prefs = snapshot.preferences
        assert not prefs.missing()
        assert prefs.requirements.term == 30 and prefs.requirements.term_operator == "eq"
        assert prefs.requirements.min_coverage == 5_000_000
        assert (prefs.budget, prefs.budget_rule, prefs.frequency) == (
            Decimal(1000),
            "lt",
            Frequency.MONTHLY,
        )
    finally:
        app.close()
    reopened = Controller(tmp_path)
    try:
        assert reopened.needs.latest(token, thread) == snapshot
        other_thread, other_token = reopened.new_chat()
        register(reopened, other_token, other_thread)
        assert reopened.needs.latest(other_token, other_thread) is None
        edit = event(
            reopened,
            token,
            thread,
            "profile_edit",
            {
                "customer_id": customer,
                "expected_revision": 1,
                "profile": {**PROFILE, "dob": "1992-12-16"},
            },
        )
        assert reopened.handle(token, thread, edit).component.kind == "CUSTOMER_FORM"
        assert reopened.needs.latest(token, thread) is None
        assert (
            ask(reopened, token, thread, "Recommend family protection").component.kind
            == "NEEDS_ASSESSMENT"
        )
        assert reopened.needs.latest(token, thread).version == 3
    finally:
        reopened.close()


def test_optional_and_mandatory_preferences_keep_distinct_meaning(tmp_path):
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        result = ask(
            app,
            token,
            thread,
            "Recommend pure term; coverage around 50 lakh; around 30 years; annual; no budget limit; must include accidental-death rider",
        )
        assert result.component.kind == "RECOMMENDATIONS"
        prefs = app.needs.latest(token, thread).preferences
        assert not prefs.missing()
        assert prefs.coverage_target == 5_000_000 and prefs.requirements.min_coverage is None
        assert prefs.requirements.flexible_term
        assert prefs.required_riders == ("accidental-death",) and not prefs.optional_riders
        assert prefs.budget_rule == "unlimited"
        result = ask(
            app, token, thread, "Recommend pure term with an optional accidental death rider"
        )
        assert result.component.kind == "RECOMMENDATIONS"
        prefs = app.needs.latest(token, thread).preferences
        assert prefs.optional_riders == ("accidental-death",) and not prefs.required_riders
    finally:
        app.close()
