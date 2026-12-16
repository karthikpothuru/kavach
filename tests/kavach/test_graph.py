from pathlib import Path

import pytest

from kavach.domain import BusinessError, State
from kavach.graph import WorkflowGraphs
from kavach.routing import Agent, Intent, TextRequest
from kavach.transitions import require_transition


def test_checkpoint_and_read_only_path(tmp_path: Path):
    file = tmp_path / "kavach_checkpoints.db"

    def handler(state):
        return {"observed": state["intent"]}

    graph = WorkflowGraphs(file, {Agent.ENQUIRY: handler, Agent.PROPOSAL: handler})
    config = graph.config("thread")
    answer = graph.transaction.invoke(
        {"thread_id": "thread", "event_id": "1", "text": "Please create a profile"}, config
    )
    assert answer["response"]["observed"] == Intent.PROFILE_CREATE
    saved = graph.transaction.get_state(config)
    assert (
        graph.query("thread", TextRequest(event_id="2", text="Compare these policies"))["response"][
            "observed"
        ]
        == Intent.POLICY_COMPARE
    )
    assert graph.transaction.get_state(config).config == saved.config
    graph.close()
    reopened = WorkflowGraphs(file, {})
    try:
        assert reopened.transaction.get_state(config).values["event_id"] == "1"
        with pytest.raises(BusinessError, match="Only read-only"):
            reopened.query("thread", TextRequest(event_id="3", text="Buy a policy"))
    finally:
        reopened.close()


def test_malformed_advice_cannot_authorize_payment(tmp_path: Path):
    seen = []

    def advisor(text):
        seen.append(text)
        return {"intent": "PAYMENT_RETRY", "unexpected": True}

    graph = WorkflowGraphs(tmp_path / "cp.db", {}, advisor=advisor, retries=2)
    try:
        frame = graph.query("thread", TextRequest(event_id="1", text="What is a policy?"))
        assert frame["agent"] == Agent.ENQUIRY
        assert len(seen) == 3
    finally:
        graph.close()


def test_payment_unknown_cannot_retry_or_issue_directly():
    require_transition(State.PAYMENT_UNKNOWN, State.PAYMENT_FAILED)
    with pytest.raises(BusinessError, match="unavailable"):
        require_transition(State.PAYMENT_UNKNOWN, State.PAYMENT_PENDING)
    with pytest.raises(BusinessError, match="unavailable"):
        require_transition(State.PROPOSAL_DRAFT, State.ISSUANCE_PENDING)
