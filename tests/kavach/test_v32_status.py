import json
import os
from secrets import token_hex
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from kavach.controller import Controller
from test_v31_onboarding import register
from test_v31_selection import prepare_approval


@pytest.mark.parametrize(
    "action, expected",
    [
        ("approve", "Review approved. Please confirm your proposal."),
        ("reject", "Underwriting declined this proposal"),
        ("request_info", "Additional information requested"),
    ],
)
def test_read_only_status_after_decision_from_separate_process(
    tmp_path, monkeypatch, action, expected
):
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        prepare_approval(app, token, thread, requires_review=True)
        initial = app.review_status(token, thread)
        assert initial["status"] == "pending"
        monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path))
        ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45)
        ui.session_state["thread"], ui.session_state["token"] = thread, token
        ui.run()
        assert not ui.exception and any("under review" in item.value for item in ui.info)
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import os, sys, json
from pathlib import Path
from kavach.reviewer import ReviewerService
from kavach.repository import unique_id
service=ReviewerService(Path(os.environ['KAVACH_RUNTIME']))
try:
    session=service.auth.login(os.environ['KAVACH_REVIEWER_KEY'])
    decision=json.load(sys.stdin)
    status=service.submit(session,decision | {'event_id':unique_id(),'remarks':'Confirm the coverage objective.'})
    assert status['status']==decision['action'],status
finally:
    service.close()
""",
            ],
            input=json.dumps(
                {k: v for k, v in initial.items() if k in {"review_id", "version", "round"}}
                | {"action": action}
            ),
            text=True,
            env=os.environ | {"PYTHONPATH": "src", "KAVACH_REVIEWER_KEY": token_hex(32)},
            check=True,
            timeout=30,
        )
        history = app.chat.history(token, thread)
        with monkeypatch.context() as disabled:
            disabled.setattr(
                app.approvals, "_pending", lambda *_: pytest.fail("poll invoked graph")
            )
            disabled.setattr(app.enquiry, "answer", lambda *_: pytest.fail("poll invoked provider"))
            for _ in range(3):
                assert app.review_status(token, thread)["status"] == action
        assert app.chat.history(token, thread) == history
        ui.run()
        assert not ui.exception
        assert expected in {item.value for item in [*ui.info, *ui.subheader]}
        if action == "approve":
            assert "Approve" in {item.label for item in ui.button}
        if action == "request_info":
            assert any(item.label == "Your response" for item in ui.text_area)
    finally:
        app.close()
