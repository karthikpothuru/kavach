import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
import pytest

from kavach.actions import BusinessActions, CommandInput
from kavach.approvals import Actor, ApprovalFlow, GateEvent
from kavach.domain import BusinessError, CustomerInput, Nominee, ProposalInput
from kavach.graph import WorkflowGraphs
from kavach.routing import Agent, TextRequest
from kavach.proposal import ProposalService, Selection
from kavach.repository import BusinessRepository
from kavach.settings import read_config
from kavach.underwriting import Underwriting
from test_proposal import Catalogue, INPUT, NOW, PRODUCT


def prepared(tmp_path, *, referral=False):
    rules_dir = Path("config")
    rates, rules = read_config(rules_dir)
    repo = BusinessRepository(tmp_path / "kavach_business.db")
    actions = BusinessActions(repo, lambda: NOW)
    proposals = ProposalService(actions, rates, rules, Catalogue())
    thread, token = repo.create_thread()

    def command(id_, current=None):
        return CommandInput(
            id=id_,
            thread_id=thread,
            workflow_id=current["workflow_id"] if current else None,
            revision=current["revision"] if current else None,
            proposal_version=current["proposal_version"] if current else None,
        )

    active = proposals.select(
        token,
        command("select"),
        Selection(product_id=PRODUCT.doc_id, product_version=PRODUCT.version),
    )
    profile = CustomerInput(
        first_name="Demo",
        last_name="Customer",
        dob=date(1991, 12, 16),
        phone="9000000000",
        email="demo@example.test",
    )
    active = proposals.profile(token, command("profile", active), profile)
    quote = proposals.quote(token, command("quote", active), INPUT)
    draft = proposals.proposal(
        token,
        command("proposal", quote),
        ProposalInput(
            quote_id=quote["quote"]["id"],
            nominees=(Nominee(name="Demo", share=100),),
            declarations_confirmed=True,
            requires_review=referral,
        ),
    )
    decision = Underwriting(actions, rates, rules).submit(token, command("underwrite", draft))
    return actions, thread, token, decision


def explicit(notice, identifier, action):
    return GateEvent(event_id=identifier, action=action, **notice)


def test_three_gates_after_reopening_checkpointer(tmp_path):
    actions, thread, token, decision = prepared(tmp_path)
    workflow = decision["workflow_id"]
    path = tmp_path / "kavach_checkpoints.db"
    with closing(sqlite3.connect(path, check_same_thread=False)) as database:
        flow = ApprovalFlow(actions, SqliteSaver(database))
        first = flow.start(token, thread, workflow)
        assert first["gate"] == "G01"

    with closing(sqlite3.connect(path, check_same_thread=False)) as database:
        flow = ApprovalFlow(actions, SqliteSaver(database))
        assert flow.pending(token, thread, workflow) == first
        _, other = actions.repository.create_thread()
        with pytest.raises(BusinessError, match="unavailable"):
            flow.resume(Actor(other), explicit(first, "foreign", "approve"))
        with pytest.raises(BusinessError, match="current approval"):
            flow.resume(
                Actor(token),
                explicit(first, "stale", "approve").model_copy(
                    update={"proposal_version": first["proposal_version"] + 1}
                ),
            )
        with pytest.raises(BusinessError, match="does not match"):
            flow.resume(
                Actor(token),
                explicit(first, "forge", "approve").model_copy(update={"interrupt_id": "forged"}),
            )
        e1 = explicit(first, "decision-1", "approve")
        second = flow.resume(Actor(token), e1)["gate"]
        with pytest.raises(BusinessError, match="already submitted"):
            flow.resume(Actor(token), e1)
        assert second["gate"] == "G02"
        third = flow.resume(Actor(token), explicit(second, "decision-2", "accept"))["gate"]
        assert third["gate"] == "G03"
        finished = flow.resume(Actor(token), explicit(third, "decision-3", "authorize"))
        assert finished["gate"] is None
        assert finished["workflow"]["status"] == "PAYMENT_PENDING"
        with actions.repository.connection() as db:
            assert [x[0] for x in db.execute("SELECT gate FROM approvals ORDER BY rowid")] == [
                "G01",
                "G02",
                "G03",
            ]
            assert db.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 0


def test_referral_requires_distinct_synthetic_actor(tmp_path):
    actions, thread, token, decision = prepared(tmp_path, referral=True)
    with closing(sqlite3.connect(tmp_path / "cp.db", check_same_thread=False)) as database:
        flow = ApprovalFlow(actions, SqliteSaver(database), reviewer_key="test-reviewer")
        notice = flow.start(token, thread, decision["workflow_id"])
        assert notice["gate"] == "REVIEW"
        event = explicit(notice, "reviewed", "approve")
        with pytest.raises(BusinessError, match="synthetic reviewer"):
            flow.resume(Actor(token), event)
        assert flow.resume(Actor(token, "test-reviewer"), event)["gate"]["gate"] == "G01"


def test_expired_quote_blocks_approval_but_allows_revision(tmp_path):
    from datetime import timedelta

    actions, thread, token, decision = prepared(tmp_path)
    with closing(sqlite3.connect(tmp_path / "cp.db", check_same_thread=False)) as database:
        flow = ApprovalFlow(actions, SqliteSaver(database))
        gate = flow.start(token, thread, decision["workflow_id"])
        actions.clock = lambda: NOW + timedelta(hours=25)
        with pytest.raises(BusinessError, match="quote has expired"):
            flow.resume(Actor(token), explicit(gate, "too-late", "approve"))
        result = flow.resume(Actor(token), explicit(gate, "revise", "modify"))
        assert result["workflow"]["status"] == "PROPOSAL_DRAFT"


def test_read_only_pause_and_crash_after_gate_commit(tmp_path, monkeypatch):
    actions, thread, token, decision = prepared(tmp_path)
    workflow = decision["workflow_id"]
    graphs = WorkflowGraphs(
        tmp_path / "cp.db", {Agent.ENQUIRY: lambda _: {"text": "Grounded example"}}
    )
    flow = ApprovalFlow(actions, graphs.saver)
    start = flow.start(token, thread, workflow)
    assert (
        graphs.query(thread, TextRequest(event_id="read", text="What is this policy?"))["response"][
            "text"
        ]
        == "Grounded example"
    )
    assert flow.pending(token, thread, workflow) == start
    original = actions.execute

    def crash(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("simulated process loss")

    with monkeypatch.context() as failing:
        failing.setattr(actions, "execute", crash)
        with pytest.raises(RuntimeError, match="process loss"):
            flow.resume(Actor(token), explicit(start, "first-gate", "approve"))
    graphs.close()
    with closing(sqlite3.connect(tmp_path / "cp.db", check_same_thread=False)) as database:
        flow = ApprovalFlow(actions, SqliteSaver(database))
        restored = flow.recover(Actor(token), thread, workflow)
        assert restored["gate"] == "G02"
        with actions.repository.connection() as ledger:
            assert ledger.execute("SELECT COUNT(*) FROM approvals").fetchone()[0] == 1
