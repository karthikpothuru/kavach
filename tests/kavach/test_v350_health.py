"""Owner-approved D01 boundary, frequency and immutable evidence checks."""

from datetime import UTC, datetime, timedelta
from io import BytesIO
from pypdf import PdfReader
import pytest
from kavach.controller import Controller
from kavach.domain import Frequency
from test_v31_selection import send
from test_v330_rating import GOLDENS
from test_v340_payment import authorize
import test_v340_proposal as proposals


@pytest.mark.parametrize(
    "start,end",
    [
        ("2028-02-29", "2029-02-28"),
        ("2027-02-28", "2028-02-28"),
        ("2027-01-31", "2028-01-31"),
        ("2027-04-30", "2028-04-30"),
    ],
)
@pytest.mark.parametrize("frequency", ["monthly", "annual"])
def test_d01(tmp_path, monkeypatch, start, end, frequency):
    now = datetime.fromisoformat(start).replace(tzinfo=UTC)
    app = Controller(tmp_path, clock=lambda: now)
    original = proposals.request_for
    monkeypatch.setattr(
        proposals,
        "request_for",
        lambda r, p: original(r, p).model_copy(update={"frequency": Frequency(frequency)}),
    )
    row = next(r for r in GOLDENS if r["policy_id"] == "NTL-HEAL-101")
    try:
        token, thread, quote = authorize(app, row)
        assert quote["validity_years"] == 1 and quote["request"]["frequency"] == frequency
        assert quote["request"]["term_years"] == 10
        send(app, token, thread, "payment", {"mode": "SUCCESS"})
        policy = send(app, token, thread, "issue").component.details["policy_id"]

        def ledger():
            with app.repository.read() as db:
                return [
                    list(map(tuple, db.execute("SELECT * FROM " + name)))
                    for name in ("payments", "policies", "certificates")
                ]

        app.issuance.publish(token, thread, policy)
        pdf = app.issuance.certificate(token, thread, policy)
        text = " ".join(
            " ".join(page.extract_text().split()) for page in PdfReader(BytesIO(pdf)).pages
        )
        assert "Initial validity" in text and "Catalogue rating term" in text and end in text
        before = ledger()
        for offset in (-1, 0, 1):
            now = datetime.fromisoformat(end).replace(tzinfo=UTC) + timedelta(seconds=offset)
            detail = app.issuance.service(token, thread, policy)
            assert detail["start"] == start and detail["coverage_end"] == end
            assert detail["expired"] is (offset >= 0)
            reply = app.issuance.chat_answer(
                token, thread, None, "What is the validity?", selected_policy=policy
            )
            assert end in reply["text"] and "No automatic renewal" in reply["text"]
            assert ("Expired" in reply["text"]) is (offset >= 0)
        assert ledger() == before and pdf == app.issuance.certificate(token, thread, policy)
    finally:
        app.close()

def test_issued_health_automatic_renewal_chat(tmp_path):
    from test_as7_servicing import ask

    app = Controller(tmp_path)
    try:
        row = next(r for r in GOLDENS if r["policy_id"] == "AML-HEAL-104")
        token, thread, _ = authorize(app, row)
        send(app, token, thread, "payment", {"mode": "SUCCESS"})
        policy = send(app, token, thread, "issue").component.details["policy_id"]
        app.issuance.publish(token, thread, policy)
        before = app.issuance.service(token, thread, policy)
        for question in (
            "Will my health insurance policy automatically renew?",
            "Does it auto-renew?",
            "Will it renew automatically?",
            "Is it automatically renewed?",
            "Does my cover renew itself?",
        ):
            answer = ask(app, (thread, token, policy), question).text
            assert "does not renew automatically" in answer, question
            assert before["coverage_end"] in answer and "outside" in answer
        assert before == app.issuance.service(token, thread, policy)
    finally:
        app.close()
