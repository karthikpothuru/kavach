from decimal import Decimal

import pytest

from insurance_poc.exceptions import ProviderError
from kavach.controller import Controller
from test_v31_onboarding import PROFILE, ask, register

QUERY = (
    "Recommend pure term, coverage at least INR 500000, around 30 years, monthly, no budget limit"
)


@pytest.fixture
def journey(tmp_path):
    app = Controller(tmp_path)
    thread, token = app.new_chat()
    register(app, token, thread)
    yield app, token, thread
    app.close()


def test_ranks_full_eligible_catalogue_then_limits_and_cites(journey):
    app, token, thread = journey
    answer = ask(app, token, thread, QUERY)
    assert answer.component.kind == "RECOMMENDATIONS"
    snapshot = app.needs.latest(token, thread)
    result = app.recommender.generate(token, thread, snapshot)
    assert result.considered > 5 and len(result.products) == 5
    assert [row.product.doc_id for row in result.products] == [
        item.doc_id for item in answer.citations
    ]
    assert result.products == sorted(
        result.products, key=lambda row: (-row.score, row.product.doc_id)
    )
    assert result.evidence_source == "vector" and result.explanation_source == "deterministic"
    alternatives = ask(app, token, thread, "Show alternatives")
    assert alternatives.component.products
    assert {row["doc_id"] for row in alternatives.component.products}.isdisjoint(
        row["doc_id"] for row in answer.component.products
    )


def test_exact_term_and_strict_budget_never_relax(journey):
    app, token, thread = journey
    answer = ask(
        app,
        token,
        thread,
        "Recommend pure term, coverage at least INR 5000000, exactly 30 years, budget under INR 1000 monthly",
    )
    assert answer.component.products and len(answer.component.products) <= 5
    for product in answer.component.products:
        assert product["term_years"] == 30 and product["coverage"] >= 5_000_000
        assert Decimal(product["indicative_premium"]) < Decimal(1000)
    answer = ask(app, token, thread, "Recommend pure term, exactly 97 years")
    assert not answer.component.products and not answer.citations
    assert "No catalogue policy matches" in answer.text


def test_age_exclusion_and_enquiry_only_no_unsupported_price(journey):
    app, _, _ = journey
    thread, token = app.new_chat()
    register(app, token, thread, PROFILE | {"dob": "1945-12-16"})
    assert not ask(app, token, thread, QUERY).component.products
    nonterm = ask(
        app,
        token,
        thread,
        "Recommend endowment, at least INR 100000, around 20 years, annual, no budget limit",
    )
    assert nonterm.component.products
    assert all(
        row["indicative_premium"] is None and not row["available_for_purchase"]
        for row in nonterm.component.products
    )


@pytest.mark.parametrize("mode", ["invalid", "unavailable", "valid"])
def test_model_explanation_is_bounded_and_validated(journey, mode):
    app, token, thread = journey

    class Model:
        def structured(self, task, payload, schema):
            assert "Demo" not in repr(payload) and "@" not in repr(payload)
            if mode == "unavailable":
                raise ProviderError("Offline fixture")
            return {
                "explanations": [
                    {
                        "product_id": row["product_id"],
                        "source_id": row["source_id"] if mode == "valid" else "ZZZ-PURE-999",
                        "reason": row["reasons"][-1],
                    }
                    for row in payload["candidates"]
                ]
            }

    app.recommender.model = Model()
    response = ask(app, token, thread, QUERY)
    assert len(response.component.products) == 5
    result = app.recommender.generate(token, thread, app.needs.latest(token, thread))
    assert result.explanation_source == ("model" if mode == "valid" else "deterministic")
