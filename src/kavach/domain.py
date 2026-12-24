"""Validated data owned by the deterministic application."""

import re
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Identifier = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[\w-]+$")]
ProductId = Annotated[str, Field(pattern=r"^[A-Z]{3}-[A-Z]{4}-\d{3}$")]
Coverage = Annotated[int, Field(strict=True, gt=0, le=1_000_000_000)]
Term = Annotated[int, Field(strict=True, ge=1, le=99)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class BusinessError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class State(StrEnum):
    ENQUIRY = "ENQUIRY"
    PROFILE_PENDING = "PROFILE_PENDING"
    QUOTATION_READY = "QUOTATION_READY"
    PROPOSAL_DRAFT = "PROPOSAL_DRAFT"
    UNDERWRITING_PENDING = "UNDERWRITING_PENDING"
    REVIEW_PENDING = "REVIEW_PENDING"
    REVIEW_INFO_PENDING = "REVIEW_INFO_PENDING"
    PROPOSAL_INELIGIBLE = "PROPOSAL_INELIGIBLE"
    PROPOSAL_APPROVAL_PENDING = "PROPOSAL_APPROVAL_PENDING"
    PROPOSAL_APPROVED = "PROPOSAL_APPROVED"
    CONSENT_PENDING = "CONSENT_PENDING"
    PURCHASE_CONFIRMATION_PENDING = "PURCHASE_CONFIRMATION_PENDING"
    PAYMENT_PENDING = "PAYMENT_PENDING"
    PAYMENT_FAILED = "PAYMENT_FAILED"
    PAYMENT_UNKNOWN = "PAYMENT_UNKNOWN"
    ISSUANCE_PENDING = "ISSUANCE_PENDING"
    ISSUANCE_RECOVERY_PENDING = "ISSUANCE_RECOVERY_PENDING"
    CERTIFICATE_PENDING = "CERTIFICATE_PENDING"
    ISSUED = "ISSUED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    REVERSED = "REVERSED"


TERMINAL = frozenset({State.ISSUED, State.CANCELLED, State.EXPIRED, State.REVERSED})


class Frequency(StrEnum):
    ANNUAL = "annual"
    MONTHLY = "monthly"


class CustomerInput(Contract):
    first_name: str = Field(min_length=2, max_length=60, repr=False)
    last_name: str = Field(min_length=2, max_length=60, repr=False)
    dob: date = Field(repr=False)
    phone: str = Field(pattern=r"^(?:\+91)?[6-9]\d{9}$", repr=False)
    email: str = Field(max_length=254, repr=False)
    country: Literal["India"] = "India"

    @field_validator("first_name", "last_name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not any(char.isalpha() for char in value) or any(
            not (char.isalpha() or char in " '-") for char in value
        ):
            raise ValueError("Enter a synthetic name.")
        return value.strip()

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        if not re.fullmatch(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", value, flags=re.ASCII):
            raise ValueError("Enter a synthetic email address.")
        return value

    def age_on(self, today: date) -> int:
        age = today.year - self.dob.year
        age -= (today.month, today.day) < (self.dob.month, self.dob.day)
        return age

    def validate_dob(self, today: date) -> None:
        if not 0 <= self.age_on(today) <= 120:
            raise BusinessError("INVALID_DOB", "Provide a valid date of birth.")


class Product(Contract):
    doc_id: ProductId
    version: Identifier
    uin: str
    insurer: str
    policy_type: str
    term_years: Term
    coverage: Coverage
    riders: tuple[Identifier, ...] = ()


class Nominee(Contract):
    name: str = Field(min_length=2, max_length=80, repr=False)
    share: Decimal = Field(gt=0, le=100, decimal_places=2)
    relationship: str | None = Field(None, min_length=2, max_length=60, repr=False)


class QuoteInput(Contract):
    product_id: ProductId
    product_version: Identifier
    coverage: Coverage
    term_years: Term
    frequency: Frequency
    riders: tuple[Identifier, ...] = Field(default=(), max_length=4)

    @field_validator("riders")
    @classmethod
    def unique_riders(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("Duplicate riders.")
        return value


class IllustrationInputs(Contract):
    payment_years: Term | None = None
    health_cover: Literal["individual", "family"] | None = None
    annual_contribution: Decimal | None = Field(None, gt=0, le=20_000_000, decimal_places=2)


class IllustrativeQuoteInput(QuoteInput):
    illustration: IllustrationInputs


class ProposalInput(Contract):
    quote_id: Identifier
    nominees: tuple[Nominee, ...] = Field(max_length=5)
    declarations_confirmed: bool | None = None
    requires_review: bool | None = None

    def validate_nominees(self) -> None:
        if not self.nominees or sum(nominee.share for nominee in self.nominees) != Decimal("100"):
            raise BusinessError("INVALID_NOMINEES", "Use one to five nominees totaling 100%.")


class LifeProposalDetail(Contract):
    category: Literal["pure_term", "endowment", "whole_life", "ulip"]


class HealthProposalDetail(Contract):
    category: Literal["health_indemnity"]
    cover: Literal["individual"]


class CriticalIllnessProposalDetail(Contract):
    category: Literal["critical_illness"]


class CategoryProposalInput(ProposalInput):
    detail: Annotated[
        LifeProposalDetail | HealthProposalDetail | CriticalIllnessProposalDetail,
        Field(discriminator="category"),
    ]
