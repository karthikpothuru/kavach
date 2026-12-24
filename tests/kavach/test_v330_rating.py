"""Independent catalogue fixtures, input boundaries and quote-only workflow gates."""

import csv
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from kavach.controller import Controller, provider_settings
from kavach.domain import BusinessError, IllustrationInputs, IllustrativeQuoteInput, Product
from kavach.rating import ONLINE_POLICIES, RateRepository
from kavach.settings import UniqueRateLoader, read_config
from test_chat import register_ui
from test_proposal import NOW
from test_v31_onboarding import ask, register
from test_v31_selection import send
import yaml


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


GOLDENS = csv_rows("evals/kavach_v330_quote_golden.csv")


@pytest.fixture(scope="module")
def schedules():
    products = {
        row["doc_id"]: Product(
            doc_id=row["doc_id"], version="fixture", uin=row["uin"],
            insurer=row["insurer_name"], policy_type=row["policy_type"],
            term_years=int(row["term_years"]), coverage=int(row["sum_assured_inr"]),
            riders=("accidental-death",) if row["policy_type"] == "pure_term" else (),
        )
        for row in csv_rows("data/synthetic_insurance_policies_manifest.csv")
    }
    rates, rules = read_config(Path("config"))
    return RateRepository(rates, rules, products), products


def request_for(row, product):
    return IllustrativeQuoteInput(
        product_id=product.doc_id, product_version=product.version,
        coverage=int(row["coverage_inr"]), term_years=int(row["term_years"]),
        frequency="monthly", riders=(row["rider"],) if row["rider"] else (),
        illustration=IllustrationInputs(
            payment_years=int(row["payment_years"]),
            health_cover=row["health_cover"] or None,
            annual_contribution=Decimal(row["annual_contribution"]) if row["annual_contribution"] else None,
        ),
    )


@pytest.mark.parametrize("row", GOLDENS, ids=[row["case_id"] for row in GOLDENS])
def test_policy_golden_and_three_rejection_boundaries(schedules, row):
    rates, products = schedules
    product = products[row["policy_id"]]
    age = int(row["age"])
    request = request_for(row, product)
    quote = rates.calculate(product, request, age)
    assert quote.rate_version == "illustrative-rates-v1"
    assert quote.breakdown.strategy == row["strategy"]
    assert quote.breakdown.annual_base * 100 == int(row["annual_base_paise"])
    assert quote.annual * 100 == int(row["annual_total_paise"])
    assert quote.installment * 100 == int(row["monthly_total_paise"])
    annual = rates.calculate(product, request.model_copy(update={"frequency": "annual"}), age)
    assert annual.installment == quote.annual
    if row["annual_net_investment_paise"]:
        assert quote.breakdown.annual_net_investment * 100 == int(row["annual_net_investment_paise"])
    with pytest.raises(BusinessError, match="profile age"):
        rates.calculate(product, request, 17)
    with pytest.raises(BusinessError, match="profile age"):
        rates.calculate(product, request, 61)
    with pytest.raises(BusinessError, match="coverage and term"):
        rates.calculate(product, request.model_copy(update={"coverage": product.coverage + 1}), age)
    with pytest.raises(BusinessError, match="coverage and term"):
        rates.calculate(product, request.model_copy(update={"term_years": product.term_years + 1}), age)
    if row["strategy"] == "health_indemnity":
        bad = request.illustration.model_copy(update={"health_cover": None})
        reason = "individual or family"
        individual = rates.calculate(product, request.model_copy(update={
            "illustration": request.illustration.model_copy(update={"health_cover": "individual"}),
        }), age)
        assert 0 < individual.installment < quote.installment
    elif row["strategy"] == "ulip":
        bad = request.illustration.model_copy(update={"annual_contribution": Decimal("1")})
        reason = "schedule limits"
    else:
        bad = request.illustration.model_copy(update={"payment_years": request.illustration.payment_years + 1})
        reason = "payment term"
    with pytest.raises(BusinessError, match=reason):
        rates.calculate(product, request.model_copy(update={"illustration": bad}), age)


def test_schedule_rejects_missing_duplicate_wrong_strategy_and_unrated_rider(schedules):
    repository, products = schedules
    schedule = repository.schedule
    original = schedule.model_dump()
    with pytest.raises(ValidationError, match="Duplicate illustrative policy rate"):
        type(schedule).model_validate(original | {"policies": [*original["policies"], original["policies"][0]]})
    with pytest.raises(ValidationError, match="one schedule"):
        type(schedule).model_validate(original | {"strategies": original["strategies"][:-1]})
    with pytest.raises(ValueError, match="Duplicate key"):
        yaml.load("version: first\nversion: second\n", Loader=UniqueRateLoader)
    with pytest.raises(ValueError, match="inventory"):
        RateRepository(repository.rates, repository.rules, dict(list(products.items())[:-1]))
    with pytest.raises(BusinessError, match="mapping disagrees"):
        repository.mapping(products["AML-ULIP-110"].model_copy(update={"policy_type": "whole_life"}))
    row = next(row for row in GOLDENS if row["policy_id"] == "AML-ULIP-110")
    product = products[row["policy_id"]]
    request = request_for(row, product)
    no_schedule = RateRepository(repository.rates.model_copy(update={"illustrative": None}), repository.rules)
    with pytest.raises(BusinessError, match="No illustrative rate mapping"):
        no_schedule.calculate(product, request, 35)
    with pytest.raises(BusinessError, match="riders are unavailable"):
        repository.calculate(product, request.model_copy(update={"riders": ("accidental-death",)}), 35)
    with pytest.raises(BusinessError, match="must exceed"):
        repository.calculate(product, request.model_copy(update={
            "illustration": IllustrationInputs(annual_contribution=Decimal("12000")),
        }), 59)
    with pytest.raises(ValidationError):
        IllustrativeQuoteInput.model_validate(request.model_dump() | {"frequency": "weekly", "premium": "1"})


def test_conversational_aml_quote_is_replayed_and_never_purchaseable(tmp_path, native_only):
    now = [NOW]
    app = Controller(tmp_path, clock=lambda: now[0])
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        assert not app.controls(token, thread).get("quote_options")
        ask(app, token, thread, "Select AML-ULIP-110")
        assert "annual contribution" in ask(app, token, thread, "quote request").text
        assert "annual contribution" in ask(app, token, thread, "monthly").text
        quote = ask(app, token, thread, "annual contribution INR 120000").component.details["quote"]
        assert quote["installment"] == "10000.00"
        assert quote["request"]["coverage"] == 20_000_000
        assert quote["rating"]["annual_net_investment"] == "104040.00"
        assert not app.controls(token, thread)["can_purchase"]
        repeated = ask(app, token, thread, "quote request").component.details["quote"]
        assert repeated["id"] == quote["id"]
        blocked = send(app, token, thread, "proposal", {
            "quote_id": quote["id"], "nominees": [], "declarations_confirmed": True,
        })
        assert blocked.component.code == "QUOTE_ONLY"
        rate_event = next(row for row in app.trace_history(token, thread) if row.event_type == "quote_rating")
        assert rate_event.attributes["rating_strategy"] == "ULIP"
        assert rate_event.attributes["installment_paise"] == 1_000_000
        assert rate_event.duration_ms is not None
        old_schedule = app.proposals.rates.illustrative
        changed = app.proposals.rates.model_copy(update={
            "illustrative": old_schedule.model_copy(update={"version": "illustrative-rates-v2"}),
        })
        app.proposals.rates = changed
        app.proposals.illustrations = RateRepository(changed, app.proposals.rules)
        assert "annual contribution" in ask(app, token, thread, "quote request").text
        refreshed = ask(app, token, thread, "quote monthly annual contribution INR 120000").component.details["quote"]
        assert refreshed["rate_version"] == "illustrative-rates-v2" and refreshed["id"] != quote["id"]
        now[0] += timedelta(hours=25)
        assert "annual contribution" in ask(app, token, thread, "quote request").text
        ask(app, token, thread, "Select NTL-PURE-106")
        assert "monthly or annual" in ask(app, token, thread, "quote request").text
        with app.repository.read() as db:
            for table in ("proposal_versions", "underwriting", "approvals", "payments", "policies"):
                assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    finally:
        app.close()


def test_browser_quote_only_form_and_purchase_catalogue(tmp_path, monkeypatch, native_only):
    monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path))
    ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=60).run()
    register_ui(ui)
    ui.chat_input[0].set_value("Select AML-ULIP-110").run()
    next(item for item in ui.number_input if item.label == "Annual contribution (INR)").set_value(120000)
    ui.button(key="quote_submit").click().run()
    assert not ui.exception
    assert any("Online purchase unavailable" in item.value for item in ui.caption)
    assert {item.label for item in ui.button}.isdisjoint({"Save current proposal", "Submit underwriting", "Authorize mock purchase"})
    assert any("Net illustrative amount allocated" in table.value.to_string() for table in ui.table)
    assert ONLINE_POLICIES == {"AML-PURE-109", "NTL-PURE-106", "SSI-PURE-102", "VCA-PURE-110"}


def test_illustration_for_an_online_product_cannot_create_a_proposal(tmp_path):
    app = Controller(tmp_path, clock=lambda: NOW)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        ask(app, token, thread, "Select NTL-PURE-106")
        assert app.controls(token, thread)["can_purchase"]
        product = app.enquiry.product("NTL-PURE-106")
        row = next(row for row in GOLDENS if row["policy_id"] == product.doc_id)
        request = request_for(row, product)
        quote = send(app, token, thread, "quote", request.model_dump(mode="json"))
        assert quote.component.details["quote"]["rate_version"] == "illustrative-rates-v1"
        assert not app.controls(token, thread)["can_purchase"]
        blocked = send(app, token, thread, "proposal", {
            "quote_id": quote.component.details["quote"]["id"], "nominees": [],
            "declarations_confirmed": True,
        })
        assert blocked.component.code == "QUOTE_ONLY"
        native = ask(app, token, thread, "quote monthly").component.details["quote"]
        assert native["rate_version"] == "synthetic-rates-v1"
        assert app.controls(token, thread)["can_purchase"]
    finally:
        app.close()


@pytest.mark.live
def test_windows_ollama_conversational_quotes_for_six_strategies(tmp_path, native_only):
    settings = provider_settings(Path("config/kavach-ollama.example.yaml"))
    app = Controller(tmp_path, clock=lambda: NOW, offline=False, settings=settings)
    try:
        assert app.enquiry.ingestion.report.indexed_count == 60
        assert app.enquiry.ingestion.report.dimensions == 768
        thread, token = app.new_chat()
        register(app, token, thread)
        prompts = {
            "IHC-PURE-101": "quote monthly with accidental death rider",
            "BSL-ENDO-106": "quote monthly",
            "NTL-WHOL-106": "quote monthly",
            "AML-ULIP-110": "quote monthly annual contribution INR 120000",
            "AML-HEAL-104": "quote monthly family",
            "AML-CRIT-110": "quote monthly",
        }
        for policy, prompt in prompts.items():
            ask(app, token, thread, f"Select {policy}")
            reply = ask(app, token, thread, prompt)
            assert reply.component.kind == "QUOTATION_CARD", (policy, reply.text)
            quote = reply.component.details["quote"]
            row = next(row for row in GOLDENS if row["policy_id"] == policy)
            assert Decimal(quote["installment"]) * 100 == int(row["monthly_total_paise"])
            assert quote["rate_version"] == "illustrative-rates-v1"
            assert not app.controls(token, thread)["can_purchase"]
    finally:
        app.close()
