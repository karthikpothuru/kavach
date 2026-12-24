"""Versioned, validated synthetic business configuration."""

from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from kavach.domain import Contract, Coverage, Identifier, ProductId, Term

ProductKind = Literal["pure_term", "endowment", "whole_life", "ulip", "health_indemnity", "critical_illness"]
PRODUCT_KINDS = {"pure_term", "endowment", "whole_life", "ulip", "health_indemnity", "critical_illness"}


class CoverageBand(Contract):
    up_to: Coverage
    factor: Decimal = Field(gt=0, le=10)


class StrategyRate(Contract):
    kind: ProductKind
    per_thousand: Decimal = Field(gt=0, le=100)
    family_factor: Decimal | None = Field(None, gt=1, le=5)
    allocation_rate: Decimal | None = Field(None, gt=0, lt=1)
    administration: Decimal | None = Field(None, gt=0, le=10_000, decimal_places=2)
    minimum_contribution: Decimal | None = Field(None, gt=0, le=20_000_000)
    maximum_contribution: Decimal | None = Field(None, gt=0, le=20_000_000)

    @model_validator(mode="after")
    def strategy_fields(self):
        charges = (
            self.allocation_rate, self.administration, self.minimum_contribution,
            self.maximum_contribution,
        )
        if self.kind == "ulip":
            if not all(value is not None for value in charges) or self.minimum_contribution >= self.maximum_contribution:
                raise ValueError("ULIP needs charges and ordered contribution limits.")
        elif any(value is not None for value in charges):
            raise ValueError("Contribution and investment charges apply only to ULIP.")
        if (self.kind == "health_indemnity") != (self.family_factor is not None):
            raise ValueError("A family factor is required only for health indemnity.")
        return self


class PolicyRate(Contract):
    id: ProductId
    kind: ProductKind
    coverage: Coverage
    term_years: Term
    payment_years: Term


class IllustrativeRates(Contract):
    version: Identifier
    term_factors: dict[int, Decimal]
    coverage_bands: tuple[CoverageBand, ...] = Field(min_length=1)
    strategies: tuple[StrategyRate, ...]
    policies: tuple[PolicyRate, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_mappings(self):
        kinds = [row.kind for row in self.strategies]
        if set(kinds) != PRODUCT_KINDS or len(kinds) != len(PRODUCT_KINDS):
            raise ValueError("Supply exactly one schedule for each rating strategy.")
        if len({row.id for row in self.policies}) != len(self.policies):
            raise ValueError("Duplicate illustrative policy rate.")
        bounds = [band.up_to for band in self.coverage_bands]
        if bounds != sorted(set(bounds)):
            raise ValueError("Coverage bands must increase without duplicates.")
        if any(not 0 < factor <= 10 for factor in self.term_factors.values()):
            raise ValueError("Invalid illustrative term factor.")
        if any(
            row.term_years not in self.term_factors or row.payment_years > row.term_years
            or row.coverage > bounds[-1] for row in self.policies
        ):
            raise ValueError("Policy mapping is outside the configured rating schedule.")
        return self


class AgeBand(Contract):
    minimum: int = Field(ge=18, le=60)
    maximum: int = Field(ge=18, le=60)
    factor: Decimal = Field(gt=0, le=10)


class Rates(Contract):
    version: Identifier
    per_thousand: Decimal = Field(gt=0, le=100)
    age_bands: tuple[AgeBand, ...] = Field(min_length=1)
    term_factors: dict[int, Decimal] = Field(min_length=1)
    annual_riders: dict[str, Decimal]
    monthly_factor: Decimal = Field(gt=0, le=10)
    illustrative: IllustrativeRates | None = None

    @model_validator(mode="after")
    def verify_rates(self):
        if self.illustrative is not None and self.illustrative.version == self.version:
            raise ValueError("Illustrative and purchase rates require distinct versions.")
        ages = []
        for band in self.age_bands:
            if band.minimum > band.maximum:
                raise ValueError("Age band starts after its end.")
            ages.extend(range(band.minimum, band.maximum + 1))
        if sorted(ages) != list(range(18, 61)):
            raise ValueError("Rate age bands must cover 18–60 exactly once.")
        if any(
            not 1 <= term <= 99 or not 0 < factor <= 10
            for term, factor in self.term_factors.items()
        ):
            raise ValueError("Invalid term factor.")
        if any(not 0 < amount <= 100_000 for amount in self.annual_riders.values()):
            raise ValueError("Invalid synthetic rider price.")
        return self


class RankingWeights(Contract):
    coverage: int = Field(30, ge=0, le=100)
    affordability: int = Field(25, ge=0, le=100)
    term: int = Field(20, ge=0, le=100)
    objective: int = Field(15, ge=0, le=100)
    riders: int = Field(10, ge=0, le=100)


class CategoryLifecycle(Contract):
    kind: ProductKind
    proposal: Identifier
    underwriting: Identifier
    certificate: Identifier

    @model_validator(mode="after")
    def check_supported_strategies(self):
        expected = self.kind.replace("_", "-") + "-v1"
        if (self.proposal, self.underwriting, self.certificate) != (expected,) * 3:
            raise ValueError("Category lifecycle versions must identify supported strategies.")
        return self


class LifecycleRules(Contract):
    version: Identifier
    categories: tuple[CategoryLifecycle, ...]
    declaration: Literal["synthetic-accuracy-v1"] = "synthetic-accuracy-v1"
    purchase_policies: tuple[ProductId, ...] = ()

    @model_validator(mode="after")
    def check_inventory(self):
        if len(self.categories) != len(PRODUCT_KINDS) or {row.kind for row in self.categories} != PRODUCT_KINDS:
            raise ValueError("Configure one lifecycle strategy mapping per category.")
        if len(set(self.purchase_policies)) != len(self.purchase_policies):
            raise ValueError("Duplicate purchase activation policy.")
        return self


class Rules(Contract):
    version: Identifier
    max_maturity_age: int = Field(ge=60, le=120)
    referral_coverage: int = Field(gt=0)
    quote_hours: int = Field(gt=0, le=24)
    proposal_days: int = Field(gt=0, le=7)
    payment_attempts: int = Field(ge=1, le=3)
    processing_seconds: int = Field(ge=1, le=180)
    max_steps: int = Field(ge=8, le=30)
    structured_retries: int = Field(ge=0, le=2)
    recommendation_weights: RankingWeights = Field(default_factory=RankingWeights)
    lifecycle: LifecycleRules | None = None


class UniqueRateLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate key in the configuration.")
        return super().construct_mapping(node, deep=deep)


def read_config(directory: Path) -> tuple[Rates, Rules]:
    rates = yaml.load(
        (directory / "kavach-premium-rates.yaml").read_text(encoding="utf-8"), Loader=UniqueRateLoader
    )
    rules = yaml.load(
        (directory / "kavach-business-rules.yaml").read_text(encoding="utf-8"), Loader=UniqueRateLoader
    )
    return Rates.model_validate(rates), Rules.model_validate(rules)
