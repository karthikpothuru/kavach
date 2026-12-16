import pytest

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.evaluation import PROFILE
from insurance_poc.rag.requirements import ClarificationNeeded, extract_requirements


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_period_bounds_and_direct_uin_lookup(config, monkeypatch, backend):
    config.vector_store.provider = backend
    app = initialize_application(config, offline=True)
    try:
        sid = app.create_session()

        def ask(text):
            return app.process_message(Message(session_id=sid, text=text))

        assert "Profile ready" in ask(PROFILE).text
        assert ask(
            "Find a 40-year pure term policy with minimum INR 1 crore coverage "
            "and at least 30 days grace period"
        ).policy_ids == ("SSI-PURE-102",)
        assert "New insurance conversation" in ask("new chat").text
        assert ask(
            "Find a 40-year pure term policy with minimum INR 1 crore coverage "
            "and a waiting period of at most 30 days"
        ).policy_ids == ("VCA-PURE-110",)

        def unexpected_embedding(_text):
            pytest.fail("Direct policy lookup must not embed a search query.")

        monkeypatch.setattr(app.embedding, "embed_query", unexpected_embedding)
        reply = ask("What is the minimum coverage for ssi674n35v01?")
        assert reply.policy_ids == ("SSI-PURE-102",)
        assert "[SSI-PURE-102 | UIN: SSI674N35V01]" in reply.text
        assert ask("UIN: SSI674N35V01").policy_ids == ("SSI-PURE-102",)
        comparison = ask("Compare SSI674N35V01 with SSI-PURE-102 and VCA-PURE-110")
        assert comparison.policy_ids == ("SSI-PURE-102", "VCA-PURE-110")
        unknown = ask("What is the grace period for SSI999N99V99?")
        assert not unknown.policy_ids and "unavailable" in unknown.text
    finally:
        app.close_application()


def test_day_operators_are_local_to_their_field_and_replace_previous_bounds():
    first = extract_requirements(
        "Find pure term with minimum 1 crore coverage and waiting period of 60 days "
        "and a minimum grace period of 15 days",
        None,
        {},
    )
    assert first.min_coverage == 10_000_000
    assert first.waiting_period_days == 60 and first.waiting_period_days_operator is None
    assert first.grace_days_operator == "gte"
    changed = extract_requirements(
        "Change grace period to 30 days and free-look period of up to 30 days", first, {}
    )
    assert changed.grace_days == 30 and changed.grace_days_operator is None
    assert changed.freelook_days == 30 and changed.freelook_days_operator == "lte"
    assert changed.waiting_period_days == 60
    with pytest.raises(ClarificationNeeded) as caught:
        extract_requirements("Find pure term with grace of 15 days and grace of 30 days", None, {})
    (issue,) = caught.value.draft.issues
    assert issue.reason == "conflict" and issue.field == "grace_days"
    assert issue.bounds == (("eq", 15), ("eq", 30))
