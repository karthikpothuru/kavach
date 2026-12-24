from secrets import token_hex

import pytest
from streamlit.testing.v1 import AppTest

from kavach.cli import main
from kavach.controller import Controller
from test_v31_onboarding import register
from test_v31_selection import approve, prepare_approval


def test_customer_ui_hides_reviewer_control_and_portal_retains_authority(tmp_path, monkeypatch):
    reviewer_secret = token_hex(24)
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        gate = prepare_approval(app, token, thread, requires_review=True)
        assert gate["gate"] == "REVIEW"
        reply = approve(app, token, thread, gate, "approve", "customer-review")
        assert reply.component.code == "REVIEWER_REQUIRED"
    finally:
        app.close()

    monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path))
    monkeypatch.setenv("KAVACH_REVIEWER_KEY", reviewer_secret)
    ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45)
    ui.session_state["thread"] = thread
    ui.session_state["token"] = token
    ui.run()
    assert not ui.exception
    assert any("proposal is under review" in item.value for item in ui.info)
    assert not any("reviewer" in item.label.casefold() for item in ui.text_input)
    assert "Approve" not in {item.label for item in ui.button}

    portal = AppTest.from_string(
        "from kavach.reviewer_ui import main\nmain()", default_timeout=45
    ).run()
    assert not portal.table
    portal.text_input[0].set_value(reviewer_secret)
    portal.button[0].click().run()
    portal.selectbox(key="review-selection").select_index(0).run()
    next(control for control in portal.radio if control.label == "Decision").set_value("approve")
    portal.checkbox[0].check()
    next(
        button for button in portal.button if button.label == "Submit reviewer decision"
    ).click().run()
    assert not portal.exception
    ui.run()
    assert not ui.exception
    assert "Approve" in {item.label for item in ui.button}


def test_retired_operator_flag_is_rejected_before_credentials(monkeypatch):
    monkeypatch.setattr(
        "kavach.cli.getpass", lambda _: pytest.fail("Retired command asked for a credential")
    )
    with pytest.raises(SystemExit) as exit_code:
        main(["--operator-review"])
    assert exit_code.value.code == 2


@pytest.mark.parametrize(
    "decision, expected", [("approve", "CONSENT_PENDING"), ("cancel", "CANCELLED")]
)
def test_explicit_customer_decision_and_restart(tmp_path, decision, expected):
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        gate = prepare_approval(app, token, thread)
    finally:
        app.close()
    reopened = Controller(tmp_path)
    try:
        assert reopened.approval_recovery(token, thread) == gate
        reply = approve(reopened, token, thread, gate, decision, "after-restart")
        assert reply.component.kind != "ERROR_CARD"
        assert reopened.controls(token, thread)["workflow"]["status"] == expected
        duplicate = approve(reopened, token, thread, gate, decision, "another-event")
        assert duplicate.component.code == "STALE_GATE"
    finally:
        reopened.close()
