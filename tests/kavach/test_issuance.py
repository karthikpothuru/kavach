from io import BytesIO

from pypdf import PdfReader
import pytest

from kavach.domain import BusinessError
from kavach.issuance import DISCLAIMER, Issuance
from kavach.purchase import PayInput, PaymentMode, Purchase
from test_purchase import authorized, stamp


def settled(tmp_path, mode=PaymentMode.SUCCESS):
    actions, thread, token, current, rules = authorized(tmp_path)
    result = Purchase(actions, rules).pay(token, stamp(thread, current, "pay"), PayInput(mode=mode))
    return actions, thread, token, result


def test_issuance_pdf_ownership_and_repeat(tmp_path):
    actions, thread, token, payment = settled(tmp_path)
    wording = [{"text": "The training wording provides a grace period.", "page_start": 1}]
    service = Issuance(actions, tmp_path / "certificates", wording=lambda _: wording)
    event = stamp(thread, payment, "issue")
    issued = service.issue(token, event)
    assert service.issue(token, event) == issued
    policy = issued["policy_id"]
    with pytest.raises(BusinessError, match="not ready"):
        service.certificate(token, thread, policy)
    published = service.publish(token, thread, policy)
    assert service.publish(token, thread, policy) == published
    certificate = service.certificate(token, thread, policy)
    text = " ".join(PdfReader(BytesIO(certificate)).pages[0].extract_text().split())
    assert DISCLAIMER in text
    assert service.words(token, thread, policy, "What is the grace period?")["evidence"] == wording
    assert not service.words(token, thread, policy, "How do I surrender?")["evidence"]
    stranger, secret = actions.repository.create_thread()
    with pytest.raises(BusinessError, match="unavailable"):
        service.certificate(secret, stranger, policy)
    with actions.repository.connection() as database:
        assert database.execute("SELECT COUNT(*) FROM policies").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 1


def test_recover_issuance_and_certificate_failures(tmp_path):
    actions, thread, token, payment = settled(tmp_path, PaymentMode.ISSUANCE_FAILURE)

    def render_failure(path, snapshot):
        raise OSError("fixture disk failure")

    service = Issuance(actions, tmp_path / "certificates", render=render_failure)
    failed = service.issue(token, stamp(thread, payment, "first"))
    assert failed["issuance_failure"]
    issued = service.issue(token, stamp(thread, failed, "second"))
    policy = issued["policy_id"]
    with pytest.raises(BusinessError, match="Retry"):
        service.publish(token, thread, policy)
    assert service.service(token, thread, policy)["status"] == "CERTIFICATE_PENDING"
    assert (
        Issuance(actions, tmp_path / "certificates").publish(token, thread, policy)["status"]
        == "ISSUED"
    )


def test_controlled_reversal_after_exhausted_issuance_recovery(tmp_path):
    actions, thread, token, row = settled(tmp_path)

    def before_insert(stage):
        if stage == "before_policy_insert":
            raise OSError("simulated unrecoverable issuance error")

    service = Issuance(actions, tmp_path / "certificates", fault=before_insert)
    with pytest.raises(BusinessError, match="does not qualify"):
        service.reverse(token, stamp(thread, row, "early"))
    for attempt in range(3):
        row = service.issue(token, stamp(thread, row, f"failed-{attempt}"))
    assert service.reverse(token, stamp(thread, row, "reverse"))["status"] == "REVERSED"
    with actions.repository.connection() as database:
        assert database.execute("SELECT COUNT(*) FROM policies").fetchone()[0] == 0
        assert database.execute("SELECT status FROM payments").fetchone()[0] == "REVERSED"
