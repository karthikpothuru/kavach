import pytest
from pydantic import ValidationError
from secrets import token_hex

from kavach.controller import Controller
from kavach.domain import BusinessError
from kavach.repository import unique_id
from kavach.review_auth import ReviewerAuth
from kavach.reviewer import ReviewerService
from test_v31_onboarding import register
from test_v31_selection import prepare_approval
from test_v31_selection import approve, send


@pytest.fixture
def review_case(tmp_path):
    app = Controller(tmp_path)
    thread, token = app.new_chat()
    register(app, token, thread)
    prepare_approval(app, token, thread, requires_review=True)
    key = token_hex(24)
    service = ReviewerService(tmp_path, ReviewerAuth(read_key=lambda: key), flow=app.approvals)
    session = service.auth.login(key)
    review = service.queue(session)["items"][0]
    payload = {
        "review_id": review["id"],
        "version": review["version"],
        "round": review["round"],
        "event_id": unique_id(),
    }
    yield app, service, session, thread, token, review, payload
    app.close()


@pytest.mark.parametrize(
    "action,remarks",
    [
        ("approve", ""),
        ("reject", "  Coverage review declined.  "),
        ("request_info", "Confirm the cover objective."),
    ],
)
def test_decisions_are_validated_and_durable(review_case, action, remarks):
    app, service, session, thread, token, _, payload = review_case
    event = payload | {"action": action, "remarks": remarks}
    with pytest.raises(BusinessError, match="Sign in"):
        service.submit(token, event)
    result = service.submit(session, event)
    assert service.submit(session, event) == result
    with pytest.raises(BusinessError, match="Reload"):
        service.submit(session, event | {"event_id": unique_id()})
    with app.repository.connection() as db:
        assert tuple(db.execute("SELECT action,remarks FROM review_decisions").fetchone()) == (
            action,
            remarks.strip(),
        )
        assert db.execute("SELECT count(*) FROM review_intents").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM payments").fetchone()[0] == 0


def test_refuses_blank_unsafe_and_stale(review_case):
    app, service, session, _, _, _, payload = review_case
    for action, remarks in [
        ("reject", " "),
        ("request_info", ""),
        ("approve", "Contact demo@example.test"),
        ("request_info", "<script>bad</script>"),
    ]:
        with pytest.raises(ValidationError):
            service.submit(session, payload | {"action": action, "remarks": remarks})
    with pytest.raises(BusinessError, match="Reload"):
        service.submit(session, payload | {"action": "approve", "round": 2})
    with app.repository.connection() as db:
        assert db.execute("SELECT count(*) FROM review_decisions").fetchone()[0] == 0


def test_referral_approval_only_opens_existing_customer_gates(review_case):
    app, service, session, thread, token, _, payload = review_case
    assert service.submit(session, payload | {"action": "approve"})["status"] == "approve"
    for index, (code, decision) in enumerate(
        (("G01", "approve"), ("G02", "accept"), ("G03", "authorize"))
    ):
        gate = app.controls(token, thread)["gate"]
        assert gate["gate"] == code
        assert (
            approve(app, token, thread, gate, decision, f"v32-explicit-{index}").component.kind
            != "ERROR_CARD"
        )
        with app.repository.connection() as db:
            assert db.execute("SELECT count(*) FROM payments").fetchone()[0] == 0
    assert app.controls(token, thread)["workflow"]["status"] == "PAYMENT_PENDING"


def test_information_response_is_version_bound_and_reassessed(review_case):
    app, service, session, thread, token, review, payload = review_case
    assert (
        service.submit(
            session,
            payload | {"action": "request_info", "remarks": "Confirm the coverage objective."},
        )["status"]
        == "request_info"
    )
    assert app.controls(token, thread)["workflow"]["status"] == "REVIEW_INFO_PENDING"
    answer = {
        "review_id": review["id"],
        "version": review["version"],
        "round": review["round"],
        "response": "Family income protection.",
    }
    response = send(app, token, thread, "review_information", answer)
    assert response.component.gate["gate"] == "REVIEW"
    new = service.queue(session)["items"][0]
    assert (new["version"], new["round"]) == (review["version"] + 1, review["round"] + 1)
    assert service.detail(session, new["id"])["previous"][0]["response"] == answer["response"]
    assert send(app, token, thread, "review_information", answer).component.code == "REVIEW_STALE"
    with pytest.raises(BusinessError, match="already been used"):
        service.submit(session, payload | {"action": "approve"})
    assert app.controls(token, thread)["gate"]["gate"] == "REVIEW"
