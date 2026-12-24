from io import BytesIO
import json

from pypdf import PdfReader
import pytest

from kavach.controller import Controller
from kavach.domain import BusinessError
from kavach.issuance import DISCLAIMER, render_certificate
from test_proposal import NOW
from test_v31_onboarding import PROFILE, register
from test_v31_selection import approve, prepare_approval, send


@pytest.fixture
def issued_certificate(tmp_path):
    app = Controller(tmp_path, clock=lambda: NOW)
    thread, token = app.new_chat()
    customer = register(app, token, thread)
    nominees = [
        {"name": "Demo Nominee One", "share": "60", "relationship": "Spouse"},
        {"name": "Demo Nominee Two", "share": "40", "relationship": "Sibling"},
    ]
    gate = prepare_approval(app, token, thread, nominees=nominees)
    for index, action in enumerate(("approve", "accept", "authorize")):
        reply = approve(app, token, thread, gate, action, f"approval-{index}")
        assert reply.component.kind != "ERROR_CARD"
        gate = app.controls(token, thread).get("gate")
    assert (
        send(app, token, thread, "payment", {"mode": "SUCCESS"}).component.details["payment_status"]
        == "SUCCESS"
    )
    policy = send(app, token, thread, "issue").component.details["policy_id"]
    assert app.issuance.publish(token, thread, policy)["status"] == "ISSUED"
    yield app, token, thread, customer, policy
    app.close()


def test_issuer_fields_and_immutable_regeneration(issued_certificate):
    app, token, thread, customer, policy = issued_certificate
    original = app.issuance.certificate(token, thread, policy)
    pages = PdfReader(BytesIO(original)).pages
    text = " ".join(" ".join(page.extract_text().split()) for page in pages)
    for field in (
        "Insurance Certificate",
        policy,
        "NTL-PURE-106",
        "Demo Applicant",
        "1991-12-16",
        "35",
        "India",
        "Demo Nominee One",
        "Spouse",
        "60%",
        "Demo Nominee Two",
        "Sibling",
        "40%",
        "5,000,000",
        "30 years",
        "Monthly",
        "916.67",
        "2026-12-16",
        "2056-12-16",
        DISCLAIMER,
    ):
        assert field in text
    assert PROFILE["email"] not in text and PROFILE["phone"] not in text
    assert "Premium payment term" not in text
    with app.repository.connection() as db:
        snapshot = json.loads(
            db.execute("SELECT snapshot FROM policies WHERE id=?", (policy,)).fetchone()[0]
        )
        assert snapshot["receipt"] in text
    edited = send(
        app,
        token,
        thread,
        "profile_edit",
        {
            "customer_id": customer,
            "expected_revision": 1,
            "profile": PROFILE | {"first_name": "Changed"},
        },
    )
    assert edited.component.kind == "CUSTOMER_FORM"
    app.issuance.publish(token, thread, policy)
    assert app.issuance.certificate(token, thread, policy) == original
    stranger, anonymous = app.new_chat()
    with pytest.raises(BusinessError, match="unavailable"):
        app.issuance.certificate(anonymous, stranger, policy)


def test_multipage_layout_and_legacy_fields(issued_certificate, tmp_path):
    app, _, _, _, policy = issued_certificate
    with app.repository.connection() as db:
        snapshot = json.loads(
            db.execute("SELECT snapshot FROM policies WHERE id=?", (policy,)).fetchone()[0]
        )
    snapshot.pop("insured")
    snapshot["proposal"]["nominees"] = [
        {
            "name": f"Nominee {i} " + "Long Given Name " * 4,
            "share": "20",
            "relationship": "Extended synthetic family relationship under review",
        }
        for i in range(1, 6)
    ]
    path = tmp_path / "multipage.pdf"
    render_certificate(path, snapshot)
    texts = [" ".join(page.extract_text().split()) for page in PdfReader(path).pages]
    assert len(texts) >= 2
    assert all(DISCLAIMER in text and "Insurance Certificate" in text for text in texts)
    assert "Not recorded" in texts[0]
    combined = " ".join(texts)
    assert all(f"Nominee {i}" in combined for i in range(1, 6))
