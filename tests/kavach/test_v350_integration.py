"""AS-8 integrated scenarios. Each ID owns an independent synthetic runtime."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, UTC
from decimal import Decimal
from secrets import token_hex
import pytest
from kavach.controller import Controller
from kavach.domain import BusinessError
from kavach.repository import unique_id
from kavach.review_auth import ReviewerAuth
from kavach.reviewer import ReviewerService
from test_as7_servicing import issued
from test_as7_trace_lifecycle import execute
from test_as332_golden import explore, finish, FIRST_SEARCH
from test_as333_golden import replacement
from test_as334_golden import select_quote
from test_v31_onboarding import PROFILE, ask, event, register
from test_v31_selection import approve, prepare_approval, send
from test_v330_rating import GOLDENS, request_for
from test_v340_payment import authorize
from test_v340_proposal import payload_for
from test_v340_review import item_for
from test_v340_underwriting import draft_version


def case(i):
    return f"C35-G{i:02}"


def start(path):
    return Controller(path, clock=lambda: datetime(2026, 12, 16, tzinfo=UTC))


@pytest.fixture
def portal(tmp_path):
    app = start(tmp_path)
    try:
        yield app
    finally:
        app.close()


def product(code):
    return next(r for r in GOLDENS if r["policy_id"] == code)


@pytest.mark.parametrize("i", range(1, 14), ids=case)
def test_discovery(portal, i):
    app = portal
    if i == 8:
        thread, token, policy = issued(app)
        before = app.issuance.certificate(token, thread, policy)
        result = ask(app, token, thread, FIRST_SEARCH)
        assert result.thread_id != thread and result.citations
        assert all(r["coverage"] >= 20_000_000 for r in result.component.products)
        assert app.issuance.certificate(token, thread, policy) == before
        return
    thread, token = app.new_chat()
    request = event(
        app, token, thread, "profile", PROFILE if i != 12 else PROFILE | {"dob": "1969-12-16"}
    )
    reply = app.handle(token, thread, request)
    if i == 1:
        assert 1 <= len(reply.recommendation_preview.products) <= 5
        assert app.handle(token, thread, request) == reply
        with app.repository.read() as db:
            assert db.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 1
    elif i == 2:
        profile = app.registration(token, thread)["id"]
        resumed, _ = app.new_chat(token)
        assert register(app, token, resumed, {"customer_id": profile}) == profile
        assert ask(app, token, resumed, "Show ULIP policies").citations
        stranger, other = app.new_chat()
        assert not app.proposals.profiles(other, stranger)
    elif i in {3, 4}:
        result = ask(
            app, token, thread, "ulip" if i == 4 else "please share policy based on my profile"
        )
        assert 1 <= len(result.citations) <= 5 and not app.actions.current(token, thread)
        if i == 4:
            assert all(
                p["policy_type"] == "ulip" and p["available_for_purchase"]
                for p in result.component.products
            )
    elif i in {5, 7}:
        if i == 7:
            prepare_approval(app, token, thread, requires_review=True)
        before = app.controls(token, thread)
        result = ask(
            app,
            token,
            thread,
            "Show pure term insurance policies for 20 years."
            if i == 5
            else "Show me eligible pure term insurance policies with a sum assured of 20 lakh and a policy term of 20 years.",
        )
        assert not result.citations and app.controls(token, thread) == before
        assert not any(
            p.policy_type == "pure_term" and p.term_years == 20
            for p in app.enquiry.products.values()
        )
    elif i == 6:
        result = ask(app, token, thread, "pure term insurance with 20,00,000 premium; for 20 years")
        prefs = app.needs.latest(token, thread).preferences
        assert prefs.requirements.term == 20 and prefs.budget == Decimal(2000000)
        assert "monthly" in result.text and "annual" in result.text
    else:
        code = "CGF-PURE-105" if i in {10, 11, 13} else "NTL-PURE-106"
        p = app.enquiry.product(code)
        response = app.handle(token, thread, select_quote(app, token, thread, code))
        if i == 12:
            assert response.component.code == "QUOTE_UNAVAILABLE" and not app.actions.current(
                token, thread
            )
            return
        assert app.controls(token, thread)["quote_options"]
        if i == 13:
            assert "quote_id" not in app.controls(token, thread)
            assert (
                app.quote_metadata(p.model_dump(mode="json"), 35)["quote_availability"]["status"]
                == "Additional details required"
            )
            return
        row = product(code)
        payload = request_for(row, p).model_dump(mode="json")
        if i == 9:
            payload.pop("illustration")
        if i == 11:
            payload["term_years"] = 20
        response = send(app, token, thread, "quote", payload)
        if i == 11:
            assert response.component.kind == "ERROR_CARD" and "quote_id" not in app.controls(
                token, thread
            )
        else:
            quote = response.component.details["quote"]
            assert Decimal(quote["installment"]) * 100 == int(row["monthly_total_paise"])
            assert quote["rate_version"] == app.capabilities.records[code].rate_version


@pytest.mark.parametrize(
    "code",
    [
        "NTL-PURE-106",
        "NTL-WHOL-106",
        "BSL-ENDO-106",
        "AML-ULIP-110",
        "AML-HEAL-104",
        "AML-CRIT-110",
    ],
    ids=[case(n) for n in range(14, 20)],
)
def test_products(portal, code):
    app = portal
    token, thread, quote = authorize(app, product(code))
    assert (
        send(app, token, thread, "payment", {"mode": "SUCCESS"}).component.details["payment_status"]
        == "SUCCESS"
    )
    policy = send(app, token, thread, "issue").component.details["policy_id"]
    app.issuance.publish(token, thread, policy)
    assert app.issuance.certificate(token, thread, policy).startswith(b"%PDF")
    record = app.issuance.service(token, thread, policy)
    assert record["product"]["doc_id"] == code and record["premium"] == quote["installment"]
    if "HEAL" in code:
        assert record["end"] == "2027-12-16"
    if "WHOL" in code:
        assert record["end"] == "2091-12-16"
    if "ULIP" in code:
        assert Decimal(record["rating"]["annual_net_investment"]) > 0
    with app.repository.read() as db:
        gates = [r[0] for r in db.execute("SELECT gate FROM approvals ORDER BY rowid")]
        assert [g for g in gates if g in {"G01", "G02", "G03"}] == ["G01", "G02", "G03"]
        assert len(gates) == (4 if "ULIP" in code else 3)
        for table, count in [("payments", 1), ("policies", 1)]:
            assert db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0] == count


@pytest.mark.parametrize("i", [20, 21, 22, 23, 25], ids=case)
def test_reviews(tmp_path, i):
    app = start(tmp_path)
    token, command, _ = draft_version(app, product("AML-HEAL-104"), requires_review=True)
    thread = command.thread_id
    assert send(app, token, thread, "submit").component.gate["gate"] == "REVIEW"
    key = token_hex(24)

    def reviewer():
        return ReviewerService(tmp_path, ReviewerAuth(read_key=lambda: key), flow=app.approvals)

    service = reviewer()
    if i == 25:
        service.close()
        app.close()
        app = start(tmp_path)
        service = reviewer()
    try:

        def decide(action):
            session = service.auth.login(key)
            item = item_for(service, session, command.workflow_id)
            return session, dict(
                review_id=item["id"],
                version=item["version"],
                round=item["round"],
                event_id=unique_id(),
                action=action,
                remarks="Confirm the coverage objective.",
            )

        if i == 23:
            pairs = [decide("approve"), decide("reject")]

            def submit(pair):
                try:
                    return service.submit(*pair)["status"]
                except BusinessError as exc:
                    assert "Reload" in str(exc)
                    return "stale"

            with ThreadPoolExecutor(2) as pool:
                assert list(pool.map(submit, pairs)).count("stale") == 1
            return
        action = {21: "reject", 22: "request_info"}.get(i, "approve")
        session, data = decide(action)
        assert service.submit(session, data)["status"] == action
        if i == 21:
            assert app.controls(token, thread)["workflow"]["status"] == "PROPOSAL_INELIGIBLE"
            assert (
                send(app, token, thread, "payment", {"mode": "SUCCESS"}).component.kind
                == "ERROR_CARD"
            )
            return
        if i == 22:
            reply = send(
                app,
                token,
                thread,
                "review_information",
                {
                    "review_id": data["review_id"],
                    "round": 1,
                    "version": 1,
                    "response": "Individual protection.",
                },
            )
            assert reply.component.gate["gate"] == "REVIEW"
            session, data = decide("approve")
            assert data["round"] == data["version"] == 2
            service.submit(session, data)
        gate = app.controls(token, thread)["gate"]
        assert gate["gate"] == "G01"
        approve(app, token, thread, gate, "approve", unique_id())
        assert app.controls(token, thread)["gate"]["gate"] == "G02"
    finally:
        service.close()
        app.close()


@pytest.mark.parametrize("i", [24, 26, 27, 28, 29, 30], ids=case)
def test_recovery(tmp_path, i):
    if i == 29:
        off, none, _ = execute(tmp_path / "off", enabled=False)
        on, wire, ids = execute(tmp_path / "fake", enabled=True)
        assert off == on and wire and not none
        assert all(
            x.encode() not in b"".join(wire)
            for x in [*ids, "Private prompt", "Demo Nominee", "demo@example.test", "NTL-PURE-106"]
        )
        return
    app = start(tmp_path)
    try:
        if i == 24:
            token, thread, _ = authorize(app, product("AML-CRIT-110"))
            send(app, token, thread, "payment", {"mode": "SUCCESS"})
            app.close()
            app = start(tmp_path)
            policy = send(app, token, thread, "issue").component.details["policy_id"]
            assert send(app, token, thread, "issue").component.details["policy_id"] == policy
            with app.repository.read() as db:
                assert db.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 1
            return
        if i == 27:
            thread, token = app.new_chat()
            register(app, token, thread)
            gate = prepare_approval(app, token, thread)
            approve(app, token, thread, gate, "approve", unique_id())
            assert ask(app, token, thread, "Show ULIP policies").citations
            stale = app.controls(token, thread)["gate"]
            app.handle(token, thread, replacement(app, token, thread))
            view = app.controls(token, thread)
            assert not view.get("quote_id") and not view.get("gate")
            assert (
                approve(app, token, thread, stale, "accept", unique_id()).component.kind
                == "ERROR_CARD"
            )
            return
        first, token, policy = issued(app)
        original = app.issuance.certificate(token, first, policy)
        if i == 30:
            stranger, other = app.new_chat()
            with pytest.raises(BusinessError):
                app.issuance.certificate(other, stranger, policy)
            assert (
                send(app, token, first, "payment", {"mode": "SUCCESS"}).component.kind
                == "ERROR_CARD"
            )
            assert not app.issuance.policies(other, stranger)
            return
        second = explore(app, token, first)
        row = product("NTL-HEAL-101")
        p = app.enquiry.product(row["policy_id"])
        ask(app, token, second, "Select " + p.doc_id)
        request = request_for(row, p).model_dump(mode="json")
        request["illustration"]["health_cover"] = "individual"
        quote = send(app, token, second, "quote", request).component.details["quote"]
        send(app, token, second, "proposal", payload_for(row, quote))
        send(app, token, second, "submit")
        new = finish(app, token, second)
        assert new != policy and len(app.issuance.policies(token, second)) == 2
        assert app.issuance.certificate(token, first, policy) == original
        if i == 28:
            assert (
                app.issuance.chat_answer(token, second, None, "What is the sample exclusion?")[
                    "outcome"
                ]
                == "CLARIFY"
            )
            answer = app.issuance.chat_answer(
                token, second, None, "What is the sample exclusion?", selected_policy=new
            )
            assert answer["evidence"] and all(
                r["doc_id"] == p.doc_id and r["uin"] == p.uin for r in answer["evidence"]
            )
    finally:
        app.close()
