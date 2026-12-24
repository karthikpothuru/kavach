"""Deterministic quotation-only schedules for the existing synthetic catalogue."""

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from kavach.domain import BusinessError, Contract, Frequency, IllustrationInputs, IllustrativeQuoteInput, Product
from kavach.settings import Rates, Rules

PAISE = Decimal("0.01")
ONLINE_POLICIES = frozenset({"AML-PURE-109", "NTL-PURE-106", "SSI-PURE-102", "VCA-PURE-110"})


def can_purchase(product: Product) -> bool:
    return product.policy_type == "pure_term" and product.doc_id in ONLINE_POLICIES


def money(value: Decimal) -> Decimal:
    return value.quantize(PAISE, rounding=ROUND_HALF_UP)


class RatingBreakdown(Contract):
    strategy: str
    payment_years: int
    annual_base: Decimal
    annual_riders: Decimal
    coverage_factor: Decimal
    family_factor: Decimal
    annual_contribution: Decimal | None = None
    annual_allocation_charge: Decimal | None = None
    annual_administration: Decimal | None = None
    annual_net_investment: Decimal | None = None
    health_cover: str | None = None


@dataclass(frozen=True)
class Illustration:
    rate_version: str
    age_factor: Decimal
    term_factor: Decimal
    base_rate: Decimal
    annual: Decimal
    installment: Decimal
    breakdown: RatingBreakdown


class RateRepository:
    """Bind the explicitly versioned schedule to authoritative catalogue attributes."""

    def __init__(self, rates: Rates, rules: Rules, products=None):
        self.rates = rates
        self.rules = rules
        self.schedule = rates.illustrative
        self.mappings = {row.id: row for row in self.schedule.policies} if self.schedule else {}
        self.strategies = {row.kind: row for row in self.schedule.strategies} if self.schedule else {}
        if products is not None and self.schedule:
            if set(self.mappings) != set(products):
                raise ValueError("Illustrative rate mappings must match the catalogue inventory.")
            for product in products.values():
                row = self.mapping(product)
                strategy = self.strategies[row.kind]
                self.calculate(product, IllustrativeQuoteInput(
                    product_id=product.doc_id, product_version=product.version,
                    coverage=product.coverage, term_years=product.term_years, frequency=Frequency.ANNUAL,
                    illustration=IllustrationInputs(
                        health_cover="individual" if row.kind == "health_indemnity" else None,
                        annual_contribution=strategy.maximum_contribution,
                    ),
                ), 18)

    def mapping(self, product):
        row = self.mappings.get(product.doc_id)
        if row is None:
            raise BusinessError("MISSING_RATE", "No illustrative rate mapping exists for this policy.")
        if (row.kind, row.term_years, row.coverage) != (
            product.policy_type, product.term_years, product.coverage,
        ):
            raise BusinessError("RATE_MAPPING", "The illustrative rate mapping disagrees with the catalogue.")
        return row

    def options(self, product, age):
        if product.doc_id not in self.mappings or self.age_factor(product, age) is None:
            return None
        row = self.mapping(product)
        strategy = self.strategies[row.kind]
        return {
            "payment_years": row.payment_years,
            "riders": sorted(self.rates.annual_riders.keys() & set(product.riders)),
            "health_cover": ("individual", "family") if strategy.family_factor else (),
            "minimum_contribution": strategy.minimum_contribution,
            "maximum_contribution": strategy.maximum_contribution,
        }

    def age_factor(self, product, age):
        if product.policy_type == "pure_term" and age + product.term_years > self.rules.max_maturity_age:
            return None
        return next(
            (row.factor for row in self.rates.age_bands if row.minimum <= age <= row.maximum),
            None,
        )

    def calculate(self, product: Product, request: IllustrativeQuoteInput, age: int) -> Illustration:
        row = self.mapping(product)
        strategy = self.strategies[row.kind]
        inputs = request.illustration
        if (
            request.product_id != product.doc_id or request.product_version != product.version
            or request.coverage != row.coverage or request.term_years != row.term_years
        ):
            raise BusinessError("UNSUPPORTED_COMBINATION", "Use the selected policy's current coverage and term.")
        if inputs.payment_years not in (None, row.payment_years):
            raise BusinessError("PAYMENT_TERM", "Use the simulated payment term shown for this policy.")
        age_factor = self.age_factor(product, age)
        if age_factor is None:
            raise BusinessError("QUOTE_AGE", "The profile age is outside the illustrative rating limits.")
        if not set(request.riders) <= self.rates.annual_riders.keys() & set(product.riders):
            raise BusinessError("UNSUPPORTED_RIDER", "One or more riders are unavailable for this policy.")
        if (row.kind == "health_indemnity") != (inputs.health_cover is not None):
            raise BusinessError("HEALTH_COVER", "Choose individual or family cover for health quotations only.")
        if (row.kind == "ulip") != (inputs.annual_contribution is not None):
            raise BusinessError("ULIP_CONTRIBUTION", "Supply an annual contribution for ULIP quotations only.")

        term_factor = self.schedule.term_factors[row.term_years]
        coverage_factor = Decimal(1) if row.kind == "pure_term" else next(
            band.factor for band in self.schedule.coverage_bands if row.coverage <= band.up_to
        )
        family_factor = strategy.family_factor if inputs.health_cover == "family" else Decimal(1)
        base = (
            Decimal(row.coverage) / 1000 * strategy.per_thousand * age_factor
            * term_factor * coverage_factor * family_factor
        )
        if row.kind in {"endowment", "whole_life"}:
            base *= Decimal(row.term_years) / row.payment_years
        riders = sum((self.rates.annual_riders[rider] for rider in request.riders), Decimal(0))
        allocation = administration = net = None
        contribution = inputs.annual_contribution
        if row.kind == "ulip":
            if not strategy.minimum_contribution <= contribution <= strategy.maximum_contribution:
                raise BusinessError("ULIP_CONTRIBUTION", "Annual contribution is outside the simulated schedule limits.")
            allocation = money(contribution * strategy.allocation_rate)
            administration = strategy.administration
            net = money(contribution - money(base) - riders - allocation - administration)
            if net <= 0:
                raise BusinessError("ULIP_CONTRIBUTION", "Annual contribution must exceed the simulated charges.")
            annual = contribution
        else:
            annual = base + riders
        periodic = money(annual if request.frequency == Frequency.ANNUAL else annual / 12)
        if periodic <= 0:
            raise BusinessError("INVALID_PREMIUM", "The illustrative premium must round to a positive amount.")
        return Illustration(
            self.schedule.version, age_factor, term_factor, strategy.per_thousand,
            money(annual), periodic,
            RatingBreakdown(
                strategy=row.kind, payment_years=row.payment_years, annual_base=money(base),
                annual_riders=money(riders), coverage_factor=coverage_factor, family_factor=family_factor,
                annual_contribution=contribution, annual_allocation_charge=allocation,
                annual_administration=administration, annual_net_investment=net,
                health_cover=inputs.health_cover,
            ),
        )
