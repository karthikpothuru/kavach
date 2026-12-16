import pytest

from insurance_poc.config import Settings
from kavach.domain import BusinessError
from kavach.enquiry import Enquiry


@pytest.fixture
def enquiry():
    rag = Enquiry(Settings(), offline=True)
    try:
        yield rag
    finally:
        rag.close()


def test_anonymous_search_strict_filters_and_versioned_handoff(enquiry):
    answer = enquiry.answer({"thread_id": "new", "text": "Find pure term policies for 30 years"})
    assert [item["doc_id"] for item in answer["products"]] == ["NTL-PURE-106"]
    product = enquiry.product(answer["citations"][0]["uin"], enquiry.version)
    assert product.coverage == 5_000_000
    assert product.term_years == 30
    assert answer["citations"][0]["insurer"] == product.insurer
    with pytest.raises(BusinessError, match="current catalogue"):
        enquiry.product(product.doc_id, "stale")
    no_match = enquiry.answer(
        {"thread_id": "new", "text": "Find pure term policies for exactly 97 years"}
    )
    assert not no_match["products"]
    assert "No matching" in no_match["text"]


def test_ordinal_followup_selection_never_crosses_thread(enquiry):
    enquiry.answer({"thread_id": "one", "text": "Find pure term policies for 40 years"})
    follow = enquiry.answer(
        {"thread_id": "one", "text": "What is the grace period for the second?"}
    )
    stranger = enquiry.answer(
        {"thread_id": "two", "text": "What is the grace period for the second?"}
    )
    assert len(follow["products"]) == 1
    assert not stranger["products"]
