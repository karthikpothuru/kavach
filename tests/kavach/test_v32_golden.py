"""Executable oracles for the 25 owner-approved reviewer scenarios."""

import json
from secrets import token_hex

import pytest
from pydantic import ValidationError

from kavach.controller import Controller
from kavach.domain import BusinessError
from kavach.review_auth import ReviewerAuth
from kavach.reviewer import ReviewerService
from kavach.repository import unique_id
from scripts.smoke_v32_browser import seed
from test_v31_onboarding import ask
from test_v31_selection import send
from test_v32_decisions import review_case
from test_v32_recovery import start


def cases(first, last):
    return [pytest.param(n, id=f"REV-G{n:02}") for n in range(first, last + 1)]


@pytest.mark.parametrize("case", cases(1, 5))
def test_golden_access(case, request, caplog):
    app, service, session, thread, token, review, payload = request.getfixturevalue(
        review_case.__name__
    )
    if case == 1:
        key = token_hex(24)
        service.auth.read_key = lambda: key
        signed_in = service.auth.login(key)
        assert service.queue(signed_in)["items"] == [review]
        assert key not in repr(signed_in) and key not in caplog.text
    elif case == 2:
        for configured in (None, token_hex(24)):
            service.auth.read_key = lambda: configured
            with pytest.raises(BusinessError, match="Sign-in failed"):
                service.auth.login("invalid")
    elif case == 3:
        for call in (
            lambda: service.queue(None),
            lambda: service.queue(None, history=True),
            lambda: service.detail(None, review["id"]),
            lambda: service.submit(None, payload | {"action": "approve"}),
        ):
            with pytest.raises(BusinessError, match="Sign in"):
                call()
    elif case == 4:
        with pytest.raises(BusinessError, match="Sign in"):
            service.submit(token, payload | {"action": "approve"})
        ask(app, token, thread, "Approve the referral")
        assert app.review_status(token, thread)["status"] == "pending"
    else:
        service.auth.logout(session)
        with pytest.raises(BusinessError, match="Sign in"):
            service.submit(session, payload | {"action": "approve"})
        now = [0]
        key = token_hex(24)
        auth = ReviewerAuth(read_key=lambda: key, clock=lambda: now[0], idle=5)
        expired = auth.login(key)
        now[0] = 5
        with pytest.raises(BusinessError, match="Sign in"):
            auth.require(expired)
        rotated = auth.login(key)
        auth.read_key = lambda: token_hex(24)
        with pytest.raises(BusinessError, match="Sign in"):
            auth.require(rotated)
    with app.repository.read() as db:
        assert db.execute("SELECT count(*) FROM review_decisions").fetchone()[0] == 0


@pytest.mark.parametrize("case", cases(6, 9))
def test_golden_queue(case, request):
    app, service, session, thread, token, review, payload = request.getfixturevalue(
        review_case.__name__
    )
    if case == 7:
        for search in (review["proposal"], review["customer"], review["policy"]):
            assert service.queue(session, search=search)["items"] == [review]
        assert not service.queue(session, search="zzzz-absent")["items"]
        return
    second, owner = seed(app)
    assert second != thread and owner != token
    queue = service.queue(session)["items"]
    assert len(queue) == 2
    assert token not in repr(queue) and owner not in repr(queue)
    if case == 6:
        send(app, owner, second, "cancel")
        assert service.queue(session)["items"] == [review]
        assert [entry["status"] for entry in service.queue(session, history=True)["items"]] == [
            "cancelled"
        ]
    elif case == 8:
        from datetime import date

        assert [row["submitted"] for row in queue] == sorted(row["submitted"] for row in queue)
        assert (
            service.queue(session, reason="Manual referral", since=date(2000, 1, 1))["items"]
            == queue
        )
        assert not service.queue(session, since=date(2099, 1, 1))["items"]
    else:
        service.submit(
            session,
            payload | {"action": "request_info", "remarks": "State the coverage objective."},
        )
        send(app, owner, second, "cancel")
        results = service.queue(session, history=True)["items"]
        assert {row["status"] for row in results} == {"request_info", "cancelled"}
        with pytest.raises(BusinessError, match="Reload"):
            service.submit(session, payload | {"action": "approve", "event_id": unique_id()})


@pytest.mark.parametrize("case", cases(10, 20))
def test_golden_decisions(case, request):
    app, service, session, thread, token, review, payload = request.getfixturevalue(
        review_case.__name__
    )
    if case in {10, 11, 12, 18}:
        other = seed(app) if case == 12 else None
        decision = payload | {
            "action": "approve",
            "remarks": "  Reviewed eligible details. " if case == 11 else "",
        }
        assert service.submit(session, decision)["status"] == "approve"
        assert app.controls(token, thread)["gate"]["gate"] == "G01"
        if case == 11:
            assert service.detail(session, review["id"])["remarks"] == "Reviewed eligible details."
        if other:
            other_thread, other_token = other
            assert app.controls(other_token, other_thread)["gate"]["gate"] == "REVIEW"
        if case == 18:
            assert service.submit(session, decision)["status"] == "approve"
            with app.repository.read() as db:
                assert db.execute("SELECT count(*) FROM review_decisions").fetchone()[0] == 1
                assert db.execute("SELECT count(*) FROM approvals").fetchone()[0] == 1
    elif case == 13:
        with app.repository.write() as db:
            db.execute(
                "UPDATE underwriting SET decision=json_set(decision,'$.outcome','INELIGIBLE') WHERE workflow_id=?",
                (review["proposal"],),
            )
        with pytest.raises(BusinessError, match="eligible referral"):
            service.submit(session, payload | {"action": "approve"})
        assert app.controls(token, thread)["gate"]["gate"] == "REVIEW"
    elif case == 14:
        assert (
            service.submit(
                session, payload | {"action": "reject", "remarks": "Coverage review declined."}
            )["status"]
            == "reject"
        )
        assert app.review_status(token, thread)["remarks"] == "Coverage review declined."
        assert (
            send(app, token, thread, "payment", {"mode": "SUCCESS"}).component.kind == "ERROR_CARD"
        )
    elif case in {15, 16}:
        with pytest.raises(ValidationError, match="reason or question"):
            service.submit(
                session,
                payload | {"action": "reject" if case == 15 else "request_info", "remarks": "  "},
            )
        assert service.queue(session)["items"] == [review]
    elif case == 17:
        service.submit(
            session,
            payload | {"action": "request_info", "remarks": "Confirm the protection objective."},
        )
        status = app.review_status(token, thread)
        assert status["status"] == "request_info"
        answer = {
            "review_id": review["id"],
            "version": review["version"],
            "round": review["round"],
            "response": "Income support.",
        }
        assert (
            send(app, token, thread, "review_information", answer).component.gate["gate"]
            == "REVIEW"
        )
        new = service.queue(session)["items"][0]
        assert new["round"] == review["round"] + 1 and new["version"] == review["version"] + 1
    elif case == 19:
        assert (
            ask(app, token, thread, "Select AML-PURE-109").component.code
            == "REPLACEMENT_CONFIRMATION_REQUIRED"
        )
        assert app.controls(token, thread)["workflow"]["workflow_id"] == review["proposal"]
        product = app.enquiry.product("AML-PURE-109")
        changed = send(
            app,
            token,
            thread,
            "select",
            {
                "product_id": product.doc_id,
                "product_version": product.version,
                "replace_confirmed": True,
            },
        )
        assert changed.workflow_id != review["proposal"]
        with pytest.raises(BusinessError, match="Reload"):
            service.submit(session, payload | {"action": "approve"})
        assert app.controls(token, thread)["workflow"]["workflow_id"] == changed.workflow_id
    else:
        first, second = start(app, "race"), start(app, "race")
        for process, event in [
            (first, payload | {"action": "approve"}),
            (
                second,
                payload
                | {"action": "reject", "remarks": "Coverage declined.", "event_id": unique_id()},
            ),
        ]:
            process.stdin.write(json.dumps(event))
            process.stdin.close()
            process.stdin = None
        results = {process.communicate(timeout=30)[0].strip() for process in (first, second)}
        assert len(results) == 2 and "REVIEW_STALE" in results
        with app.repository.read() as db:
            assert db.execute("SELECT count(*) FROM approvals").fetchone()[0] == 1
    with app.repository.read() as db:
        assert db.execute("SELECT count(*) FROM payments").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM policies").fetchone()[0] == 0
        assert (
            db.execute("SELECT count(*) FROM approvals WHERE gate != 'REVIEW'").fetchone()[0] == 0
        )
        expected = int(case in {10, 11, 12, 14, 17, 18, 20})
        assert db.execute("SELECT count(*) FROM review_decisions").fetchone()[0] == expected


@pytest.mark.parametrize("case", cases(21, 25))
def test_golden_status_and_recovery(case, request, monkeypatch):
    app, service, session, thread, token, review, payload = request.getfixturevalue(
        review_case.__name__
    )
    if case in {21, 22, 23}:
        history = app.chat.history(token, thread)
        action = {21: "approve", 22: "reject", 23: "request_info"}[case]
        service.submit(session, payload | {"action": action, "remarks": "Review information."})
        with monkeypatch.context() as polling:
            polling.setattr(
                app.approvals, "_pending", lambda *_: pytest.fail("poll read the graph")
            )
            polling.setattr(app.enquiry, "answer", lambda *_: pytest.fail("poll used the model"))
            for _ in range(3):
                result = app.review_status(token, thread)
                assert result["status"] == action
        assert app.chat.history(token, thread) == history
        if case == 21:
            assert app.controls(token, thread)["gate"]["gate"] == "G01"
        elif case == 22:
            assert app.controls(token, thread)["workflow"]["status"] == "PROPOSAL_INELIGIBLE"
        else:
            assert result["remarks"] == "Review information."
    elif case == 24:
        key = token_hex(24)
        restored = ReviewerService(app.runtime, ReviewerAuth(read_key=lambda: key))
        owner = Controller(app.runtime)
        try:
            signed_in = restored.auth.login(key)
            assert restored.queue(signed_in)["items"] == [review]
            assert owner.controls(token, thread)["gate"]["gate"] == "REVIEW"
        finally:
            restored.close()
            owner.close()
    else:
        child = start(app, "after")
        child.communicate(json.dumps(payload | {"action": "approve"}), timeout=30)
        assert child.returncode == 42
        assert app.review_status(token, thread)["status"] == "applying"
        assert service.retry(session, review["id"])["status"] == "approve"
        with app.repository.read() as db:
            assert db.execute("SELECT count(*) FROM approvals").fetchone()[0] == 1
            assert db.execute("SELECT count(*) FROM policies").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM payments").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM review_decisions").fetchone()[0] == 1
            assert db.execute("SELECT status FROM review_intents").fetchone()[0] == "APPLIED"
