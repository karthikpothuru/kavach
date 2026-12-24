from secrets import token_hex

import pytest
from streamlit.testing.v1 import AppTest

from kavach.controller import Controller
from kavach.domain import BusinessError
from kavach.reviewer import ReviewerService
from test_v31_onboarding import PROFILE, register
from test_v31_selection import prepare_approval, send


def test_dashboard_authorized_views_and_separate_sessions(tmp_path, monkeypatch):
    key = token_hex(24)
    monkeypatch.setenv("KAVACH_REVIEWER_KEY", key)
    monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path))
    app = Controller(tmp_path)
    thread, token = app.new_chat()
    register(app, token, thread)
    notice = prepare_approval(app, token, thread, requires_review=True)
    service = ReviewerService(tmp_path)
    with pytest.raises(BusinessError, match="Sign in"):
        service.queue(token)
    with pytest.raises(BusinessError, match="Sign in"):
        service.summary(token)
    session = service.auth.login(key)
    assert service.summary(session) == {
        "pending": 1,
        "approve": 0,
        "reject": 0,
        "request_info": 0,
    }
    row = service.queue(session, search="NTL-PURE-106", reason="Manual referral")["items"][0]
    assert row["proposal"] == notice["workflow_id"]
    detail = service.detail(session, row["id"])
    assert detail["coverage"] == 5_000_000 and detail["round"] == 1
    assert PROFILE["email"] not in repr(detail) and token not in repr(detail)
    assert service.queue(session, search=row["customer"])["items"] == [row]
    assert not service.queue(session, search="no match")["items"]
    first = AppTest.from_string("from kavach.reviewer_ui import main\nmain()").run()
    second = AppTest.from_string("from kavach.reviewer_ui import main\nmain()").run()
    assert not first.table and not second.table
    assert not first.metric and not second.metric
    first.text_input[0].set_value(key)
    first.button[0].click().run()
    assert not first.exception and first.table and not second.table
    assert [(metric.label, metric.value) for metric in first.metric] == [
        ("Pending", "1"),
        ("Approved", "0"),
        ("Rejected", "0"),
        ("Information requested", "0"),
    ]
    assert not second.metric
    assert all(widget.value != key for widget in first.text_input)
    send(app, token, thread, "cancel")
    assert not service.queue(session)["items"]
    assert service.summary(session)["pending"] == 0
    assert service.queue(session, history=True)["items"][0]["status"] == "cancelled"
    service.close()
    app.close()
