from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from kavach.actions import BusinessActions, CommandInput
from kavach.domain import BusinessError, CustomerInput, Nominee, Product, ProposalInput, QuoteInput
from kavach.proposal import ProposalService, Selection, price_quote
from kavach.repository import BusinessRepository
from kavach.settings import read_config
from pathlib import Path

NOW = datetime(2026, 12, 16, tzinfo=UTC)
PRODUCT = Product(
    doc_id="NTL-PURE-106",
    version="catalogue-v1",
    uin="fixture",
    insurer="Synthetic",
    policy_type="pure_term",
    term_years=30,
    coverage=5_000_000,
    riders=("accidental-death",),
)
INPUT = QuoteInput(
    product_id=PRODUCT.doc_id,
    product_version=PRODUCT.version,
    term_years=30,
    coverage=5_000_000,
    frequency="monthly",
)


class Catalogue:
    def product(self, product_id, version):
        assert (product_id, version) == (PRODUCT.doc_id, PRODUCT.version)
        return PRODUCT


def test_decimal_rounding_and_missing_rate():
    rates, rules = read_config(Path("config"))
    result = price_quote(rates, rules, PRODUCT, INPUT, 35, NOW, "test-id")
    assert result.annual == Decimal("11000.00")
    assert result.installment == Decimal("916.67")
    assert result.expires_at == NOW + timedelta(hours=24)
    with pytest.raises(BusinessError, match="Premium rates are unavailable") as missing_rate:
        price_quote(rates, rules, PRODUCT, INPUT, 61, NOW, "test-id")
    assert missing_rate.value.code == "MISSING_RATE"
    with pytest.raises(BusinessError, match="supported pure-term"):
        price_quote(rates, rules, PRODUCT, INPUT.model_copy(update={"coverage": 100}), 35, NOW, "q")


def test_owned_proposal_versions_expiry_and_duplicate_events(tmp_path):
    rates, rules = read_config(Path("config"))
    now = [NOW]
    repo = BusinessRepository(tmp_path / "business.db")
    service = ProposalService(BusinessActions(repo, lambda: now[0]), rates, rules, Catalogue())
    thread, token = repo.create_thread()

    def command(id_, workflow=None):
        return CommandInput(
            id=id_,
            thread_id=thread,
            workflow_id=workflow["workflow_id"] if workflow else None,
            revision=workflow["revision"] if workflow else None,
        )

    selected = service.select(
        token, command("1"), Selection(product_id=PRODUCT.doc_id, product_version=PRODUCT.version)
    )
    customer = CustomerInput(
        first_name="Demo",
        last_name="Profile",
        dob=date(1991, 12, 16),
        email="demo@example.test",
        phone="9000000000",
    )
    copied = service.profile(token, command("2", selected), customer)
    quote = service.quote(token, command("3", copied), INPUT)
    assert service.quote(token, command("3", copied), INPUT) == quote
    _, foreign = repo.create_thread()
    with pytest.raises(BusinessError, match="unavailable"):
        service.quote(foreign, command("4", copied), INPUT)
    input_ = ProposalInput(
        quote_id=quote["quote"]["id"], nominees=(Nominee(name="Demo", share=100),)
    )
    first = service.proposal(token, command("5", quote), input_)
    second = service.proposal(
        token, command("6", first), input_.model_copy(update={"requires_review": True})
    )
    assert second["proposal_version"] == 2
    with repo.connection() as database:
        assert database.execute("SELECT COUNT(*) FROM proposal_versions").fetchone()[0] == 2
    now[0] += timedelta(hours=25)
    with pytest.raises(BusinessError, match="expired"):
        service.proposal(token, command("7", second), input_)
    with pytest.raises(BusinessError, match="marked expired"):
        service.expire(token, command("not-expired", second))
    now[0] += timedelta(days=7)
    assert service.expire(token, command("expired", second))["status"] == "EXPIRED"
