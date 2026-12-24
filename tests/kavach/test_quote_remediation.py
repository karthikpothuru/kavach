from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError
import pytest
from streamlit.testing.v1 import AppTest
import yaml

from kavach.controller import Controller
from kavach.domain import BusinessError, QuoteInput
from kavach.issuance import DISCLAIMER
from kavach.proposal import MISSING_RATE_MESSAGE, price_quote
from kavach.settings import Rates, read_config
from kavach.ui import TRAINING_NOTICE
from scripts.audit_kavach_rates import audit
from test_chat import register_ui
from test_proposal import INPUT, NOW, PRODUCT
from test_v31_onboarding import PROFILE, ask, register
from test_v31_selection import approve, prepare_approval, send


def test_reported_quote_is_enquiry_only_and_remains_recoverable(tmp_path, monkeypatch, unavailable_schedule):
    app = Controller(tmp_path, clock=lambda: NOW)
    try:
        thread, token = app.new_chat()
        profile = register(app, token, thread, PROFILE | {"dob": "1986-01-01"})
        selected = ask(app, token, thread, "Select IHC-PURE-101")
        assert selected.component.workflow["product_id"] == "IHC-PURE-101"
        product = app.enquiry.product("IHC-PURE-101")
        error = send(
            app,
            token,
            thread,
            "quote",
            {
                "product_id": product.doc_id,
                "product_version": product.version,
                "coverage": 1_000_000,
                "term_years": 10,
                "frequency": "annual",
                "riders": ["accidental-death"],
            },
        )
        assert error.component.code == "MISSING_RATE"
        assert error.text == MISSING_RATE_MESSAGE
        assert app.registration(token, thread)["id"] == profile
        assert app.controls(token, thread)["workflow"]["status"] == "PROFILE_PENDING"
        assert "quote_id" not in app.controls(token, thread)
        assert any(entry.error_code == "MISSING_RATE" for entry in app.trace_history(token, thread))
    finally:
        app.close()

    monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path / "browser"))
    ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45).run()
    assert ui.text_input(key="customer_phone").label == "Phone"
    assert ui.text_input(key="customer_email").label == "Email"
    assert any(item.value == "Insurance Portal" for item in ui.caption)
    assert any(item.value == "Enter customer profile to begin" for item in ui.subheader)
    assert any(item.value == TRAINING_NOTICE for item in ui.caption)
    register_ui(ui)
    ui.chat_input[0].set_value("Select IHC-PURE-101").run()
    assert not ui.exception
    assert not any(button.label == "Calculate quote" for button in ui.button)
    assert any("enquiry only" in item.value for item in ui.info)
    assert any(button.label == "Cancel current workflow" for button in ui.button)
    recovery = next(item for item in ui.selectbox if item.label == "Quotable policy")
    recovery.select("NTL-PURE-106").run()
    next(button for button in ui.button if button.label == "Change selected policy").click().run()
    assert not ui.exception and not ui.chat_input[0].disabled
    assert any(button.label == "Calculate quote" for button in ui.button)
    assert any(item.value.startswith("NTL-PURE-106") for item in ui.caption)


@pytest.mark.parametrize(
    ("age", "annual"),
    [
        (18, "8800.00"),
        (30, "8800.00"),
        (31, "11000.00"),
        (40, "11000.00"),
        (41, "15400.00"),
        (50, "15400.00"),
        (51, "22000.00"),
        (60, "22000.00"),
    ],
)
def test_age_band_edges_and_no_rider(age, annual):
    rates, rules = read_config(Path("config"))
    quote = price_quote(
        rates, rules, PRODUCT, INPUT.model_copy(update={"frequency": "annual"}), age, NOW, "edges"
    )
    assert quote.annual == quote.installment == Decimal(annual)
    assert quote.annual_rider_total == 0


@pytest.mark.parametrize(
    ("frequency", "expected"), [("annual", "12500.00"), ("monthly", "1041.67")]
)
def test_rated_term_and_coverage_with_rider(frequency, expected):
    rates, rules = read_config(Path("config"))
    request = QuoteInput.model_validate(
        INPUT.model_dump() | {"frequency": frequency, "riders": ["accidental-death"]}
    )
    result = price_quote(rates, rules, PRODUCT, request, 40, NOW, "rated")
    assert result.installment == Decimal(expected) and result.annual_rider_total == 1500


@pytest.mark.parametrize("field", ["per_thousand", "age_bands"])
def test_missing_required_rate_configuration_fails_loading(field):
    config = yaml.safe_load(Path("config/kavach-premium-rates.yaml").read_text(encoding="utf-8"))
    del config[field]
    with pytest.raises(ValidationError, match=field):
        Rates.model_validate(config)


@pytest.mark.parametrize("missing", ["term_factor", "age_factor", "rider_rate"])
def test_incomplete_quote_pricing_fails_closed(missing):
    rates, rules = read_config(Path("config"))
    if missing == "term_factor":
        rates = rates.model_copy(update={"term_factors": {40: Decimal("1.2")}})
    if missing == "rider_rate":
        rates = rates.model_copy(update={"annual_riders": {}})
    request = INPUT.model_copy(update={"riders": ("accidental-death",)})
    with pytest.raises(BusinessError, match=MISSING_RATE_MESSAGE) as error:
        price_quote(
            rates, rules, PRODUCT, request, 61 if missing == "age_factor" else 40, NOW, "missing"
        )
    assert error.value.code == "MISSING_RATE"


@pytest.mark.parametrize(
    "update",
    [
        {"term_years": 29},
        {"term_years": 31},
        {"coverage": 4_999_999},
        {"coverage": 5_000_001},
        {"product_version": "invalid"},
    ],
)
def test_manipulated_catalogue_parameters_are_rejected(update):
    rates, rules = read_config(Path("config"))
    with pytest.raises(BusinessError) as error:
        price_quote(rates, rules, PRODUCT, INPUT.model_copy(update=update), 40, NOW, "tamper")
    assert error.value.code == "UNSUPPORTED_COMBINATION"


def test_unsupported_payment_frequency_is_rejected():
    with pytest.raises(ValidationError, match="frequency"):
        QuoteInput.model_validate(INPUT.model_dump() | {"frequency": "weekly"})


def test_catalogue_audit_and_strict_recommendation(tmp_path, unavailable_schedule):
    app = Controller(tmp_path, clock=lambda: NOW)
    try:
        actual = audit(app.enquiry.products.values(), app.proposals.rates, app.proposals.rules)
        assert actual["catalogue_products"] == 60 and actual["quotable_products"] == 4
        assert actual["unused_approved_term_factors"] == [20] and not actual["mapping_errors"]
        offers = {row["product_id"]: row for row in actual["products"]}
        assert offers["IHC-PURE-101"]["enquiry_only_reason"] == "NO_APPROVED_TERM_FACTOR"
        assert offers["NTL-PURE-106"]["quote_ages"] == list(range(18, 56))
        assert offers["AML-PURE-109"]["quote_ages"] == list(range(18, 46))
        thread, token = app.new_chat()
        register(app, token, thread)
        answer = ask(
            app,
            token,
            thread,
            "Recommend pure term, coverage exactly INR 1000000, exactly 10 years, annual, no budget limit",
        )
        assert answer.component.products
        assert all(
            p["term_years"] == 10
            and not p["available_for_purchase"]
            and p["indicative_premium"] is None
            for p in answer.component.products
        )
    finally:
        app.close()


def test_training_notice_text_is_preserved():
    assert (
        TRAINING_NOTICE
        == "KAVACH is a training and demonstration application. Policies, premiums and transactions are simulated. No actual insurance coverage is provided."
    )
    assert (
        DISCLAIMER
        == "Synthetic certificate issued for training and demonstration purposes only. This document is not a legally binding insurance contract and does not provide actual insurance coverage."
    )


@pytest.mark.parametrize(
    "scenario", ["DEF-GOLD-001", "DEF-GOLD-002", "DEF-GOLD-003", "DEF-GOLD-004"]
)
def test_defect_golden(scenario, tmp_path, monkeypatch, unavailable_schedule):
    app = Controller(tmp_path, clock=lambda: NOW)
    try:
        thread, token = app.new_chat()
        dob = "1930-01-01" if scenario == "DEF-GOLD-003" else "1986-01-01"
        profile = register(app, token, thread, PROFILE | {"dob": dob})

        def quote(product_id, frequency, riders):
            product = app.enquiry.product(product_id)
            return send(
                app,
                token,
                thread,
                "quote",
                {
                    "product_id": product.doc_id,
                    "product_version": product.version,
                    "coverage": product.coverage,
                    "term_years": product.term_years,
                    "frequency": frequency,
                    "riders": riders,
                },
            )

        if scenario == "DEF-GOLD-001":
            answer = ask(
                app,
                token,
                thread,
                "Recommend pure term, coverage exactly INR 1000000, exactly 10 years, annual, no budget limit",
            )
            assert "IHC-PURE-101" in {row["doc_id"] for row in answer.component.products}
            saved = app.needs.latest(token, thread)
            ask(app, token, thread, "Select IHC-PURE-101")
            assert (
                quote("IHC-PURE-101", "annual", ["accidental-death"]).component.code
                == "MISSING_RATE"
            )
            assert app.actions.current(token, thread)["status"] == "PROFILE_PENDING"
            assert app.controls(token, thread)["quote_options"] is None
            assert "NTL-PURE-106" in {
                row["doc_id"] for row in app.controls(token, thread)["quote_alternatives"]
            }
            ask(app, token, thread, "Switch to NTL-PURE-106")
            assert (
                quote("NTL-PURE-106", "annual", []).component.details["quote"]["installment"]
                == "11000.00"
            )
            assert app.needs.latest(token, thread) == saved
            assert app.registration(token, thread)["id"] == profile
        elif scenario == "DEF-GOLD-002":
            ask(app, token, thread, "Select NTL-PURE-106")
            previous = quote("NTL-PURE-106", "annual", ["accidental-death"]).component.details[
                "quote"
            ]
            current = quote("NTL-PURE-106", "monthly", []).component.details["quote"]
            assert previous["installment"] == "12500.00" and current["installment"] == "916.67"
            stale = send(
                app, token, thread, "proposal", {"quote_id": previous["id"], "nominees": []}
            )
            assert stale.component.code == "STALE_QUOTE"
        elif scenario == "DEF-GOLD-003":
            answer = ask(app, token, thread, "Find pure term policies for 30 years")
            offer = next(
                item for item in answer.component.products if item["doc_id"] == "NTL-PURE-106"
            )
            assert offer["available_for_purchase"] is False
            assert any(citation.doc_id == offer["doc_id"] for citation in answer.citations)
        else:
            gate = prepare_approval(app, token, thread)
            for index, action in enumerate(["approve", "accept", "authorize"]):
                assert (
                    approve(app, token, thread, gate, action, f"approved-{index}").component.kind
                    != "ERROR_CARD"
                )
                gate = app.controls(token, thread).get("gate")
            monkeypatch.setenv("KAVACH_RUNTIME", str(tmp_path))
            ui = AppTest.from_string("from kavach.ui import main\nmain()", default_timeout=45)
            ui.session_state["thread"], ui.session_state["token"] = thread, token
            ui.run()
            assert not ui.exception
            assert {TRAINING_NOTICE, "No real money will be collected."} <= {
                item.value for item in ui.caption
            }
    finally:
        app.close()
