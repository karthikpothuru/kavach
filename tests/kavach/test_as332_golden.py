"""Corrective golden tests for independent issued-policy and new-policy conversations."""

from decimal import Decimal
from pathlib import Path
import sqlite3
from contextlib import closing

import pytest
from streamlit.testing.v1 import AppTest

from kavach.controller import Controller
from kavach.domain import BusinessError
from kavach.repository import unique_id
from test_as7_servicing import issued
from test_v31_selection import send


FIRST_SEARCH = "looking for pure_term policy with 2 crore benifit"
PREMIUM = "pure_term with premium 20,00,000"


@pytest.fixture
def journey(tmp_path):
    app = Controller(tmp_path)
    try:
        yield app, *issued(app)
    finally:
        app.close()


def prompt(app, token, thread, text, **fields):
    return app.handle(
        token, thread, {"kind": "text", "event_id": unique_id(), "text": text, **fields}
    )


def explore(app, token, thread):
    return send(app, token, thread, "explore_policy").thread_id


def prepare(app, token, thread, product_id="AML-PURE-109"):
    reply = prompt(app, token, thread, f"Select {product_id}")
    assert reply.component.workflow["product_id"] == product_id
    product = app.enquiry.product(product_id)
    quote = send(
        app,
        token,
        thread,
        "quote",
        {
            "product_id": product.doc_id,
            "product_version": product.version,
            "coverage": product.coverage,
            "term_years": product.term_years,
            "frequency": "monthly",
        },
    )
    assert quote.component.kind == "QUOTATION_CARD"
    proposal = send(
        app,
        token,
        thread,
        "proposal",
        {
            "quote_id": quote.component.details["quote"]["id"],
            "nominees": [{"name": "Demo Nominee", "share": "100"}],
            "declarations_confirmed": True,
            "requires_review": False,
        },
    )
    assert proposal.component.kind == "PROPOSAL_SUMMARY"
    assert send(app, token, thread, "submit").component.kind == "APPROVAL_CARD"


def finish(app, token, thread):
    for expected, action in (("G01", "approve"), ("G02", "accept"), ("G03", "authorize")):
        gate = app.controls(token, thread)["gate"]
        assert gate["gate"] == expected and gate["thread_id"] == thread
        answer = app.handle(
            token,
            thread,
            {
                "kind": "approval",
                "payload": gate | {"action": action, "event_id": unique_id()},
            },
        )
        assert answer.component.kind != "ERROR_CARD"
    assert send(app, token, thread, "payment", {"mode": "SUCCESS"}).component.kind == "PAYMENT_CARD"
    result = send(app, token, thread, "issue")
    policy = result.component.details["policy_id"]
    app.issuance.publish(token, thread, policy)
    return policy


def two_policies(app, token, thread):
    other = explore(app, token, thread)
    prepare(app, token, other)
    return other, finish(app, token, other)


def test_as332_g01_two_independent_issued_journeys(journey):
    app, first, token, first_policy = journey
    second, second_policy = two_policies(app, token, first)
    assert first != second and first_policy != second_policy
    assert (
        app.controls(token, first)["workflow"]["product_id"]
        != app.controls(token, second)["workflow"]["product_id"]
    )
    assert app.issuance.certificate(token, second, first_policy).startswith(b"%PDF")
    assert app.issuance.certificate(token, first, second_policy).startswith(b"%PDF")
    with app.repository.read() as db:
        for table in ("policies", "payments", "certificates", "underwriting", "proposal_versions"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 2


def test_as332_g02_reported_search_carries_criteria_to_new_thread(journey):
    app, first, token, _ = journey
    reply = prompt(app, token, first, FIRST_SEARCH)
    assert reply.thread_id != first and reply.component.kind == "POLICY_CARDS"
    assert len(reply.component.products) >= 1 and all(
        item["policy_type"] == "pure_term" and item["coverage"] >= 20_000_000
        for item in reply.component.products
    )
    turn = app.chat.history(token, reply.thread_id)[0]
    assert turn.label == FIRST_SEARCH
    assert app.enquiry.context(reply.thread_id).requirements.min_coverage == 20_000_000
    assert app.controls(token, reply.thread_id)["workflow"] is None


def test_as332_g03_servicing_and_ambiguous_requests_do_not_start_transactions(journey):
    app, first, token, policy = journey
    threads = app.chat.threads(token)
    answer = prompt(app, token, first, "What is my paid policy premium?", selected_policy=policy)
    assert answer.thread_id == first and "916.67" in answer.text
    ambiguous = prompt(app, token, first, PREMIUM)
    assert ambiguous.thread_id == first and "Do you want to search" in ambiguous.text
    assert "916.67" not in ambiguous.text
    mixed = prompt(app, token, first, "Compare my current policy with another policy")
    assert mixed.thread_id == first and "Do you want to search" in mixed.text
    assert not (ambiguous.allowed_actions or mixed.allowed_actions)
    assert app.chat.threads(token) == threads
    blocked = prompt(app, token, first, f"Buy policy {policy}")
    assert blocked.thread_id == first and "read-only" in blocked.text


def test_as332_g04_validated_profile_reuse(journey):
    app, first, token, _ = journey
    reply = prompt(app, token, first, "I want to explore another policy.")
    assert reply.thread_id != first
    assert app.registration(token, first) == app.registration(token, reply.thread_id)
    assert app.profile_details(token, first) == app.profile_details(token, reply.thread_id)
    assert app.controls(token, reply.thread_id)["workflow"] is None
    invalid = send(app, token, reply.thread_id, "explore_policy")
    assert invalid.component.code == "JOURNEY_UNAVAILABLE"
    forged = app.handle(
        token,
        first,
        {
            "kind": "explore_policy",
            "command": {"id": unique_id(), "thread_id": reply.thread_id},
        },
    )
    assert forged.component.code == "OWNERSHIP"
    with app.repository.read() as db:
        assert db.execute("SELECT count(*) FROM customers").fetchone()[0] == 1


def test_as332_g05_three_new_gates_and_no_reused_payment(journey):
    app, first, token, _ = journey
    second = explore(app, token, first)
    old = next(
        detail.response["component"]["gate"]
        for detail in app.chat.history(token, first)
        if detail.response["component"].get("gate", {}).get("gate") == "G01"
    )
    old = {key: value for key, value in old.items() if key != "actions"}
    prepare(app, token, second)
    rejected = app.handle(
        token,
        second,
        {
            "kind": "approval",
            "payload": old | {"event_id": unique_id(), "action": "approve"},
        },
    )
    assert rejected.component.code == "OWNERSHIP"
    assert send(app, token, second, "payment", {"mode": "SUCCESS"}).component.kind == "ERROR_CARD"
    assert app.controls(token, second)["gate"]["gate"] == "G01"
    finish(app, token, second)
    with app.repository.read() as db:
        for thread in (first, second):
            rows = db.execute(
                "SELECT a.gate FROM approvals a JOIN workflows w ON w.id=a.workflow_id "
                "WHERE w.thread_id=? AND a.gate IN ('G01','G02','G03') ORDER BY a.gate",
                (thread,),
            )
            assert [row[0] for row in rows] == ["G01", "G02", "G03"]


def test_as332_g06_premium_period_and_coverage_remain_distinct(journey):
    app, first, token, _ = journey
    second = prompt(app, token, first, FIRST_SEARCH).thread_id
    reply = prompt(app, token, second, PREMIUM)
    assert reply.component.kind == "NEEDS_ASSESSMENT" and "INR 2,000,000" in reply.text
    assert "exact or a maximum" in reply.text and "monthly or annual" in reply.text
    assert "916.67" not in reply.text
    prefs = app.needs.latest(token, second).preferences
    assert prefs.budget == Decimal(2_000_000) and prefs.requirements.min_coverage == 20_000_000
    candidates = prompt(app, token, second, "annual maximum")
    assert candidates.component.kind == "RECOMMENDATIONS"
    prefs = app.needs.latest(token, second).preferences
    assert prefs.frequency == "annual" and prefs.budget_rule == "lte"
    invalid = prompt(app, token, second, "pure_term with premium 20,,00")
    assert invalid.component.code == "NEEDS_CLARIFICATION"
    assert app.needs.latest(token, second).preferences == prefs


def test_as332_g07_multiple_policy_choice_and_certificates(journey, monkeypatch):
    app, first, token, first_policy = journey
    second, other_policy = two_policies(app, token, first)
    browse = explore(app, token, second)
    ambiguous = prompt(app, token, browse, "What is my policy number?")
    assert "multiple issued policies" in ambiguous.text
    selected = prompt(
        app, token, browse, "What is the policy number?", selected_policy=first_policy
    )
    assert first_policy in selected.text and other_policy not in selected.text
    monkeypatch.setenv("KAVACH_RUNTIME", str(app.runtime))
    ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45)
    ui.session_state["thread"], ui.session_state["token"] = browse, token
    ui.run()
    ui.button(key="shortcut_policies").click().run()
    selection = ui.radio(key=f"owned-policy-{browse}")
    selection.set_value(first_policy).run()
    assert not ui.exception and len(ui.get("download_button")) == 1
    next(item for item in ui.button if item.label == "Ask about this policy").click().run()
    ui.chat_input[0].set_value("What is the policy number?").run()
    assert any(first_policy in item.value for item in ui.markdown)
    assert any("Read-only servicing" in item.value for item in ui.caption)
    next(item for item in ui.button if item.label == "Clear policy selection").click().run()
    assert not any("Read-only servicing" in item.value for item in ui.caption)
    ui.button(key="shortcut_policies").click().run()
    next(item for item in ui.button if item.label == "Close My policies").click().run()
    assert not any(item.value == "My policies" for item in ui.subheader)


def test_as332_g08_restart_recovers_and_replays_one_opening(tmp_path):
    app = Controller(tmp_path)
    first, token, old_policy = issued(app)
    raw = {"kind": "text", "event_id": unique_id(), "text": FIRST_SEARCH}
    try:
        response = app.handle(token, first, raw)
        second = response.thread_id
        prepare(app, token, second)
        pending = app.controls(token, second)["gate"]
        assert pending["gate"] == "G01"
    finally:
        app.close()
    restored = Controller(tmp_path)
    try:
        assert restored.chat.threads(token)[0] == second
        with pytest.raises(BusinessError, match="already been used"):
            restored.handle(token, first, raw | {"text": "Find ULIP policies"})
        assert restored.handle(token, first, raw) == response
        assert len(restored.chat.threads(token)) == 2
        assert (
            sum(turn.event_id == raw["event_id"] for turn in restored.chat.history(token, second))
            == 1
        )
        assert restored.controls(token, second)["gate"] == pending
        assert restored.issuance.certificate(token, second, old_policy)
    finally:
        restored.close()


def test_as332_g09_unauthorized_policies_and_journeys_are_unavailable(journey):
    app, first, token, policy = journey
    outsider, other_token = app.new_chat()
    with pytest.raises(BusinessError, match="unavailable"):
        app.handle(
            other_token, first, {"kind": "text", "event_id": unique_id(), "text": FIRST_SEARCH}
        )
    with pytest.raises(BusinessError, match="unavailable"):
        app.issuance.certificate(other_token, outsider, policy)
    with pytest.raises(BusinessError, match="unavailable"):
        app.issuance.certificate(token, outsider, policy)
    assert app.issuance.policies(other_token, outsider) == []
    invalid = app.issuance.chat_answer(
        other_token, outsider, None, f"{policy} and KAVACH-{'1' * 32} premium"
    )
    assert invalid["outcome"] == "CLARIFY"
    requested = app.issuance.chat_answer(
        other_token, outsider, None, "Policy number", selected_policy=policy
    )
    assert requested["outcome"] == "UNAVAILABLE" and policy not in requested["text"]


def test_as332_g10_first_policy_ledger_and_checkpoint_are_immutable(journey):
    app, first, token, policy = journey
    workflow = app.controls(token, first)["workflow"]["workflow_id"]
    cert = app.issuance.certificate(token, first, policy)

    def fingerprint():
        with app.repository.read() as db:
            business = [
                tuple(row) for row in db.execute("SELECT * FROM policies WHERE id=?", (policy,))
            ]
            business += [
                tuple(row) for row in db.execute("SELECT * FROM workflows WHERE id=?", (workflow,))
            ]
            for table in ("payments", "approvals", "underwriting", "proposal_versions"):
                business += [
                    tuple(row)
                    for row in db.execute(f"SELECT * FROM {table} WHERE workflow_id=?", (workflow,))
                ]
        uri = (Path(app.runtime) / "kavach_checkpoints.db").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            graph = [
                tuple(row)
                for row in db.execute(
                    "SELECT * FROM checkpoints WHERE thread_id=? ORDER BY checkpoint_id", (first,)
                )
            ]
        assert graph
        return business, graph

    before = fingerprint()
    _, second_policy = two_policies(app, token, first)
    assert second_policy != policy and fingerprint() == before
    assert app.issuance.certificate(token, first, policy) == cert
