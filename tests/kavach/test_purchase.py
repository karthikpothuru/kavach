from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
from contextlib import closing

from langgraph.checkpoint.sqlite import SqliteSaver
import pytest

from kavach.actions import CommandInput
from kavach.approvals import Actor, ApprovalFlow
from kavach.domain import BusinessError
from kavach.purchase import PayInput, PaymentMode, Purchase
from kavach.settings import read_config
from test_approvals import explicit, prepared


def stamp(thread, current, event_id):
    return CommandInput(
        id=event_id,
        thread_id=thread,
        workflow_id=current["workflow_id"],
        revision=current["revision"],
        proposal_version=current["proposal_version"],
    )


def authorized(tmp_path):
    actions, thread, token, decision = prepared(tmp_path)
    with closing(sqlite3.connect(tmp_path / "cp.db", check_same_thread=False)) as database:
        flow = ApprovalFlow(actions, SqliteSaver(database))
        gate = flow.start(token, thread, decision["workflow_id"])
        for key, action in enumerate(("approve", "accept", "authorize")):
            result = flow.resume(Actor(token), explicit(gate, f"approval-{key}", action))
            gate = result["gate"]
    _, rules = read_config(Path("config"))
    return actions, thread, token, result["workflow"], rules


@pytest.mark.parametrize(
    ("mode", "initial", "final"),
    [
        (PaymentMode.SUCCESS, "SUCCESS", "SUCCESS"),
        (PaymentMode.DUPLICATE_REQUEST, "SUCCESS", "SUCCESS"),
        (PaymentMode.FAIL_ALWAYS, "FAILED", "FAILED"),
        (PaymentMode.FAIL_ONCE, "FAILED", "SUCCESS"),
        (PaymentMode.TIMEOUT_BEFORE_COMMIT, "UNKNOWN", "FAILED"),
        (PaymentMode.TIMEOUT_AFTER_COMMIT, "UNKNOWN", "SUCCESS"),
    ],
)
def test_mock_modes(tmp_path, mode, initial, final):
    actions, thread, token, current, rules = authorized(tmp_path)
    purchase = Purchase(actions, rules)
    event = stamp(thread, current, "payment")
    result = purchase.pay(token, event, PayInput(mode=mode))
    assert result["payment_status"] == initial and result["amount_paise"] == 91667
    assert purchase.pay(token, event, PayInput(mode=mode)) == result
    if initial == "UNKNOWN":
        with pytest.raises(BusinessError, match="Reconcile"):
            purchase.pay(token, stamp(thread, result, "premature"), PayInput(retry=True))
        result = purchase.reconcile(token, stamp(thread, result, "reconcile"))
    elif mode == PaymentMode.FAIL_ONCE:
        result = purchase.pay(
            token, stamp(thread, result, "retry"), PayInput(mode=mode, retry=True)
        )
    assert result["payment_status"] == final


def test_recover_after_provider_commit_and_concurrent_duplicates(tmp_path):
    actions, thread, token, current, rules = authorized(tmp_path)
    event = stamp(thread, current, "payment")

    def fault(stage):
        if stage == "provider_commit":
            raise RuntimeError("simulated crash")

    with pytest.raises(RuntimeError, match="crash"):
        Purchase(actions, rules, fault=fault).pay(token, event, PayInput())
    purchase = Purchase(actions, rules)
    recovered = purchase.recover(token, thread, current["workflow_id"])
    assert recovered["payment_status"] == "SUCCESS"
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: purchase.pay(token, event, PayInput()), range(4)))
    assert results == [recovered] * 4
    with actions.repository.connection() as database:
        assert database.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 1


def test_no_charge_before_approval_and_attempt_cap(tmp_path):
    actions, thread, token, current = prepared(tmp_path / "bypass")
    _, rules = read_config(Path("config"))
    with pytest.raises(BusinessError, match="unavailable"):
        Purchase(actions, rules).pay(token, stamp(thread, current, "pay-no-gate"), PayInput())
    actions, thread, token, current, rules = authorized(tmp_path)
    purchase = Purchase(actions, rules)
    for attempt in range(3):
        current = purchase.pay(
            token,
            stamp(thread, current, f"limit-{attempt}"),
            PayInput(mode=PaymentMode.FAIL_ALWAYS, retry=attempt > 0),
        )
    with pytest.raises(BusinessError, match="limit"):
        purchase.pay(token, stamp(thread, current, "limit-3"), PayInput(retry=True))
