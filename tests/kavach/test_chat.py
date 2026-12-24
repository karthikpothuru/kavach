import sqlite3
import json
from contextlib import closing
from datetime import date
from io import StringIO

from streamlit.testing.v1 import AppTest

from kavach.cli import main as cli_main
from kavach.controller import Controller, command_from_view
from kavach.repository import unique_id
from test_v31_onboarding import PROFILE, register


def register_ui(ui):
    ui.text_input(key="customer_first").set_value(PROFILE["first_name"])
    ui.text_input(key="customer_last").set_value(PROFILE["last_name"])
    ui.date_input(key="customer_dob").set_value(date.fromisoformat(PROFILE["dob"]))
    ui.text_input(key="customer_phone").set_value(PROFILE["phone"])
    ui.text_input(key="customer_email").set_value(PROFILE["email"])
    ui.button(key="profile_submit").click().run()
    assert not ui.exception


def test_shared_controller_event_dedup_and_restart(tmp_path):
    app = Controller(tmp_path)
    thread, token = app.new_chat()
    enquiry = {"kind": "text", "event_id": "text1", "text": "Find pure term policies for 30 years"}
    try:
        register(app, token, thread)
        reply = app.handle(token, thread, enquiry)
        assert reply.component.kind == "POLICY_CARDS"
        assert app.handle(token, thread, enquiry) == reply
        assert (
            sum(item.event_id == enquiry["event_id"] for item in app.chat.history(token, thread))
            == 1
        )
        product = reply.component.products[0]
        command = command_from_view(thread, app.controls(token, thread), unique_id())
        app.handle(
            token,
            thread,
            {
                "kind": "select",
                "command": command,
                "payload": {"product_id": product["doc_id"], "product_version": product["version"]},
            },
        )
    finally:
        app.close()
    reopened = Controller(tmp_path)
    try:
        follow = reopened.handle(
            token,
            thread,
            {
                "kind": "text",
                "event_id": "text2",
                "text": "What is the grace period for the first?",
            },
        )
        assert follow.citations and follow.citations[0].doc_id == product["doc_id"]
        assert reopened.controls(token, thread)["workflow"]["status"] == "PROFILE_PENDING"
    finally:
        reopened.close()


def test_cli_and_streamlit_use_same_enquiry_service(tmp_path, monkeypatch, capsys):
    profile = json.dumps({"kind": "profile", "payload": PROFILE})
    monkeypatch.setattr(
        "sys.stdin", StringIO(f"{profile}\nFind pure term policies for 30 years\n/quit\n")
    )
    assert cli_main(["--runtime", str(tmp_path / "cli")]) == 0
    assert "NTL-PURE-106" in capsys.readouterr().out
    monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path / "web"))
    app = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45).run()
    assert not app.exception
    register_ui(app)
    app.chat_input[0].set_value("Find pure term policies for 30 years").run()
    assert not app.exception
    assert any("NTL-PURE-106" in item.value for item in app.caption)


def test_streamlit_full_lifecycle_and_rerun(tmp_path, monkeypatch):
    monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path))
    # Import the real entry point so the script thread reports its original filename to coverage.
    ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45).run()

    def click(label):
        button = next(item for item in ui.button if item.label == label)
        button.click().run()
        assert not ui.exception

    register_ui(ui)
    ui.chat_input[0].set_value("Find pure term policies for 30 years").run()
    click("Get a quote · NTL-PURE-106")
    next(item for item in ui.selectbox if item.label == "Premium frequency").select("monthly")
    click("Calculate quote")
    ui.text_input(key="nominee_0").set_value("Demo Nominee")
    ui.checkbox(key="declaration").check()
    click("Save current proposal")
    click("Submit underwriting")
    ui.chat_input[0].set_value("What is a policy grace period?").run()
    click("Approve")
    click("Accept consent")
    click("Authorize mock purchase")
    click("Run authorized mock payment")
    click("Issue synthetic policy")
    click("Generate certificate")
    ui.run()
    assert not ui.exception
    assert any(
        item.value.startswith("Progress") and item.value.endswith("Issued") for item in ui.caption
    )
    assert len(ui.get("download_button")) == 1
    click("My policies")
    assert not ui.exception
    assert any(item.value == "Viewed owned policies." for item in ui.markdown)
    assert len(list((tmp_path / "certificates").glob("*.pdf"))) == 1
    with closing(sqlite3.connect(tmp_path / "kavach_business.db")) as database:
        assert database.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM policies").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM approvals").fetchone()[0] == 3
