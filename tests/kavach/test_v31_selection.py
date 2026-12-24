from kavach.controller import Controller
from test_v31_onboarding import ask, event, register
from test_v31_recommendation import QUERY


def send(app, token, thread, kind, payload=None):
    raw = event(app, token, thread, kind, payload)
    if payload is None:
        del raw["payload"]
    return app.handle(token, thread, raw)


def prepare_approval(app, token, thread, *, requires_review=False, nominees=None):
    assert ask(app, token, thread, "Select NTL-PURE-106").agent_id == "proposal"
    view = app.controls(token, thread)
    product = app.enquiry.product(view["workflow"]["product_id"])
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
            "declarations_confirmed": True,
            "requires_review": requires_review,
            "nominees": nominees or [{"name": "Demo Nominee", "share": "100"}],
        },
    )
    assert proposal.component.kind == "PROPOSAL_SUMMARY"
    assert send(app, token, thread, "submit").component.kind == "APPROVAL_CARD"
    return app.controls(token, thread)["gate"]


def approve(app, token, thread, gate, decision, event_id):
    return app.handle(
        token,
        thread,
        {"kind": "approval", "payload": {**gate, "event_id": event_id, "action": decision}},
    )


def test_select_by_result_ordinal_and_reject_stale_inline(tmp_path):
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        first = ask(app, token, thread, QUERY).component
        assert len(first.products) >= 2
        assert (
            ask(app, token, thread, "Select first or second").component.code
            == "AMBIGUOUS_SELECTION"
        )
        assert ask(app, token, thread, "Select ZZZ-PURE-999").component.code == "UNKNOWN_PRODUCT"
        reply = ask(app, token, thread, "Select the second result")
        assert reply.component.workflow["product_id"] == first.products[1]["doc_id"]
        assert app.controls(token, thread)["quote_defaults"]["frequency"] == "monthly"
        other = ask(app, token, thread, "Show alternatives").component
        product = first.products[0]
        stale = send(
            app,
            token,
            thread,
            "select",
            {
                "product_id": product["doc_id"],
                "product_version": product["version"],
                "result_version": first.result_version,
            },
        )
        assert stale.component.code == "STALE_RECOMMENDATION"
        assert other.result_version > first.result_version
    finally:
        app.close()


def test_new_selection_cancels_old_quote_and_approval_but_retains_history(tmp_path):
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        gate = prepare_approval(app, token, thread)
        consent = approve(app, token, thread, gate, "approve", "prior-g01")
        assert consent.component.gate["gate"] == "G02"
        stale_gate = app.controls(token, thread)["gate"]
        prior_quote = app.controls(token, thread)["quote_id"]
        alternative = next(
            row
            for row in app.enquiry.products.values()
            if row.doc_id != "NTL-PURE-106" and row.policy_type == "pure_term"
        )
        assert (
            ask(app, token, thread, f"Switch to {alternative.doc_id}").component.code
            == "REPLACEMENT_CONFIRMATION_REQUIRED"
        )
        assert app.controls(token, thread)["gate"] == stale_gate
        picked = send(
            app,
            token,
            thread,
            "select",
            {
                "product_id": alternative.doc_id,
                "product_version": alternative.version,
                "replace_confirmed": True,
            },
        )
        assert picked.component.workflow["product_id"] == alternative.doc_id
        assert picked.workflow_id != gate["workflow_id"]
        assert "quote_id" not in app.controls(token, thread)
        rejected = approve(app, token, thread, stale_gate, "accept", "prior-consent")
        assert rejected.component.code == "STALE_GATE"
        with app.repository.connection() as db:
            assert (
                db.execute(
                    "SELECT status FROM workflows WHERE id=?", (gate["workflow_id"],)
                ).fetchone()[0]
                == "CANCELLED"
            )
            assert (
                db.execute("SELECT count(*) FROM quotes WHERE id=?", (prior_quote,)).fetchone()[0]
                == 1
            )
            assert db.execute("SELECT count(*) FROM approvals").fetchone()[0] == 1
            assert db.execute("SELECT count(*) FROM policy_selections").fetchone()[0] == 2
        next_gate = prepare_approval(app, token, thread)
        assert next_gate["gate"] == "G01" and next_gate["workflow_id"] != gate["workflow_id"]
    finally:
        app.close()


def test_unresolved_payment_prevents_change(tmp_path):
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        gate = prepare_approval(app, token, thread)
        for index, decision in enumerate(("approve", "accept", "authorize")):
            assert gate
            approve(app, token, thread, gate, decision, f"advance-{index}")
            gate = app.controls(token, thread).get("gate")
        payment = send(app, token, thread, "payment", {"mode": "TIMEOUT_AFTER_COMMIT"})
        assert payment.component.details["payment_status"] == "UNKNOWN"
        another = next(
            row.doc_id for row in app.enquiry.products.values() if row.doc_id != "NTL-PURE-106"
        )
        assert ask(app, token, thread, f"Select {another}").component.code == "SELECTION_LOCKED"
        assert app.controls(token, thread)["workflow"]["status"] == "PAYMENT_UNKNOWN"
    finally:
        app.close()
