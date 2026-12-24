import json
import os
from secrets import token_hex
import subprocess
import sys

import pytest

from kavach.domain import BusinessError
from kavach.controller import command_from_view
from kavach.repository import unique_id
from kavach.review_lock import review_lock
from kavach.reviewer import ReviewerService
from kavach.runtime_paths import runtime_path
from test_v32_decisions import review_case


CHILD = """
import json,os,sys
from pathlib import Path
from kavach.domain import BusinessError
from kavach.reviewer import ReviewerService
mode,raw=sys.argv[2],json.load(sys.stdin)
service=ReviewerService(Path(sys.argv[1]))
session=service.auth.login(os.environ['KAVACH_REVIEWER_KEY'])
if mode=='before':
    service._apply=lambda *_:os._exit(41)
elif mode=='after':
    apply=service.flow.apply_review_intent
    def lost_ack(*args):
        apply(*args)
        os._exit(42)
    service.flow.apply_review_intent=lost_ack
try:
    print(service.submit(session,raw)['status'],flush=True)
except BusinessError as error:
    print(error.code,flush=True)
finally:
    service.close()
"""


def start(app, mode):
    return subprocess.Popen(
        [sys.executable, "-c", CHILD, str(app.runtime), mode],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=os.environ | {"KAVACH_REVIEWER_KEY": token_hex(24), "PYTHONPATH": "src"},
    )


@pytest.mark.parametrize("where,exitcode,count", [("before", 41, 0), ("after", 42, 1)])
def test_recovers_process_loss_without_duplicate_gate(request, where, exitcode, count):
    app, _, _, thread, token, review, payload = request.getfixturevalue(review_case.__name__)
    pending = start(app, where)
    raw = payload | {"action": "approve"}
    _, errors = pending.communicate(json.dumps(raw), timeout=30)
    assert pending.returncode == exitcode, errors
    assert app.review_status(token, thread)["status"] == "applying"
    assert "gate" not in app.controls(token, thread)
    with app.repository.read() as db:
        assert db.execute("SELECT count(*) FROM approvals").fetchone()[0] == count
    key = token_hex(24)
    from kavach.review_auth import ReviewerAuth

    restarted = ReviewerService(app.runtime, ReviewerAuth(read_key=lambda: key))
    try:
        session = restarted.auth.login(key)
        with pytest.raises(BusinessError, match="Sign in"):
            restarted.retry(token, review["id"])
        assert restarted.retry(session, review["id"])["status"] == "approve"
        assert restarted.submit(session, raw)["status"] == "approve"
        assert app.controls(token, thread)["gate"]["gate"] == "G01"
        with app.repository.read() as db:
            assert db.execute("SELECT count(*) FROM approvals").fetchone()[0] == 1
            assert tuple(db.execute("SELECT status,attempts FROM review_intents").fetchone()) == (
                "APPLIED",
                count + 1,
            )
            assert db.execute("SELECT count(*) FROM policies").fetchone()[0] == 0
    finally:
        restarted.close()


def test_two_independent_reviewer_processes_race_and_lock_is_bounded(request):
    app, _, _, thread, token, _, payload = request.getfixturevalue(review_case.__name__)
    with review_lock(app.runtime):
        with pytest.raises(BusinessError, match="busy"):
            with review_lock(app.runtime, timeout=0.05):
                pytest.fail("A second process admission was possible")
    one, two = start(app, "race"), start(app, "race")
    for process, raw in [
        (one, payload | {"action": "approve"}),
        (
            two,
            payload
            | {
                "action": "reject",
                "event_id": "conflicting-decision",
                "remarks": "Verification declined.",
            },
        ),
    ]:
        process.stdin.write(json.dumps(raw))
        process.stdin.close()
        process.stdin = None
    results = {process.communicate(timeout=30)[0].strip() for process in (one, two)}
    assert len(results) == 2 and "REVIEW_STALE" in results and results & {"approve", "reject"}
    assert app.review_status(token, thread)["status"] in {"approve", "reject"}
    with app.repository.read() as db:
        assert db.execute("SELECT count(*) FROM review_decisions").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM approvals").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM payments").fetchone()[0] == 0


def test_deleted_checkpoint_can_be_prepared_for_current_pending_referral(request):
    app, service, session, thread, token, review, payload = request.getfixturevalue(
        review_case.__name__
    )
    with app.graphs.connection:
        app.graphs.saver.delete_thread(thread)
    assert not app.controls(token, thread).get("gate")
    assert service.retry(session, review["id"])["status"] == "pending"
    assert app.controls(token, thread)["gate"]["gate"] == "REVIEW"
    assert service.submit(session, payload | {"action": "approve"})["status"] == "approve"


def test_protected_runtime_rejected():
    for path in (
        "runtime",
        "runtime/v3.1",
        "../insurance-policy-enquiry/tmp",
        "../kavach-v3.1.1-archive/runtime",
    ):
        with pytest.raises(BusinessError, match="isolated"):
            runtime_path(path)


def test_reviewer_loses_or_wins_against_concurrent_owner_cancellation(request):
    app, _, _, thread, token, _, payload = request.getfixturevalue(review_case.__name__)
    from test_v31_selection import send

    child = start(app, "race")
    child.stdin.write(json.dumps(payload | {"action": "approve"}))
    child.stdin.close()
    child.stdin = None
    cancelled = send(app, token, thread, "cancel")
    result = child.communicate(timeout=30)[0].strip()
    workflow = app.controls(token, thread)["workflow"]
    if result == "REVIEW_STALE":
        assert cancelled.component.kind != "ERROR_CARD" and workflow["status"] == "CANCELLED"
    else:
        assert result == "approve"
        assert workflow["status"] in {"CANCELLED", "PROPOSAL_APPROVAL_PENDING"}
    with app.repository.read() as db:
        assert db.execute("SELECT count(*) FROM approvals WHERE gate='REVIEW'").fetchone()[0] <= 1
        assert db.execute("SELECT count(*) FROM payments").fetchone()[0] == 0


def test_owner_cancellation_after_intent_commit_cannot_resurrect(request):
    app, service, session, thread, token, review, payload = request.getfixturevalue(
        review_case.__name__
    )
    pending = start(app, "before")
    pending.communicate(json.dumps(payload | {"action": "approve"}), timeout=30)
    assert pending.returncode == 41
    command = command_from_view(thread, app.controls(token, thread), unique_id())
    assert (
        app.handle(token, thread, {"kind": "cancel", "command": command}).component.kind
        != "ERROR_CARD"
    )
    assert service.retry(session, review["id"])["status"] == "conflict"
    assert app.controls(token, thread)["workflow"]["status"] == "CANCELLED"
    assert not app.controls(token, thread).get("gate")
    text = app.trace.path.read_text(encoding="utf-8")
    assert token not in text and "REVIEW_STALE" not in text
