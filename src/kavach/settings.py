"""Versioned, validated synthetic business configuration."""

from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import Field, model_validator

from kavach.domain import Contract, Identifier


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

    @model_validator(mode="after")
    def verify_rates(self):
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


def read_config(directory: Path) -> tuple[Rates, Rules]:
    rates = yaml.safe_load((directory / "kavach-premium-rates.yaml").read_text(encoding="utf-8"))
    rules = yaml.safe_load((directory / "kavach-business-rules.yaml").read_text(encoding="utf-8"))
    return Rates.model_validate(rates), Rules.model_validate(rules)
