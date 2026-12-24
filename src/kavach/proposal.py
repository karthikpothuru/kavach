"""Synthetic customer, quote and proposal operations."""

import json
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal

from enum import StrEnum
from pydantic import Field

from kavach.actions import BusinessActions, CommandInput, workflow_result
from kavach.capability import Capability, CapabilityRegistry
from kavach.domain import (
    BusinessError,
    CategoryProposalInput,
    Contract,
    CustomerInput,
    Frequency,
    Identifier,
    IllustrativeQuoteInput,
    Product,
    ProposalInput,
    QuoteInput,
    State,
)
from kavach.repository import owner_digest, unique_id
from kavach.rating import ONLINE_POLICIES, PAISE, RateRepository, RatingBreakdown, can_purchase
from kavach.settings import Rates, Rules
from kavach.transitions import PREPAYMENT

QUOTE_STATES = frozenset(
    {
        State.PROFILE_PENDING,
        State.PROPOSAL_DRAFT,
        State.QUOTATION_READY,
        State.PROPOSAL_INELIGIBLE,
    }
)

MISSING_RATE_MESSAGE = "Premium rates are unavailable for the selected policy configuration."


HEALTH_NOTICE = ("Initial cover lasts one year from issuance and expires at the start of the first anniversary. "
                 "Annual renewal applies outside this simulation. No automatic renewal. Catalogue years are for rating only.")


class Quote(Contract):
    id: Identifier
    request: IllustrativeQuoteInput | QuoteInput
    rule_version: Identifier
    rate_version: Identifier
    age: int
    age_factor: Decimal
    term_factor: Decimal
    base_rate: Decimal
    annual_rider_total: Decimal
    annual: Decimal
    installment: Decimal
    expires_at: datetime
    currency: str = "INR"
    validity_years: int | None = Field(None, exclude_if=lambda value: value is None)
    rating: RatingBreakdown | None = Field(default=None, exclude_if=lambda value: value is None)


class CategoryProposalSnapshot(CategoryProposalInput):
    capability: Capability
    quote: Quote
    coverage_end: date | None = None


def anniversary(day: date, years: int) -> date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


class Selection(Contract):
    product_id: Identifier
    product_version: Identifier
    result_version: int | None = Field(None, ge=1)
    replace_confirmed: bool = Field(False, exclude_if=lambda confirmed: not confirmed)
    request_quote: bool = Field(False, exclude_if=lambda requested: not requested)


class QuoteAvailabilityStatus(StrEnum):
    AVAILABLE = "Quotation available"
    MISSING_DETAILS = "Additional details required"
    ENQUIRY_ONLY = "Enquiry only"
    INELIGIBLE = "Not eligible"


class QuoteAvailability(Contract):
    status: QuoteAvailabilityStatus
    product_supports_quotation: bool
    customer_eligible: bool | None
    configuration_rates_available: bool
    missing_frequency: bool = False
    required_riders: tuple[str, ...] = ()

    @property
    def can_request(self) -> bool:
        return self.status in {
            QuoteAvailabilityStatus.AVAILABLE,
            QuoteAvailabilityStatus.MISSING_DETAILS,
        }


class ProfileLink(Contract):
    customer_id: Identifier


class ProfileEdit(Contract):
    customer_id: Identifier
    expected_revision: int
    profile: CustomerInput


def rate_factors(rates: Rates, term: int, age: int) -> tuple[Decimal, Decimal]:
    age_factor = next(
        (band.factor for band in rates.age_bands if band.minimum <= age <= band.maximum), None
    )
    term_factor = rates.term_factors.get(term)
    if age_factor is None or term_factor is None:
        raise BusinessError("MISSING_RATE", MISSING_RATE_MESSAGE)
    return age_factor, term_factor


def quote_availability(
    rates: Rates,
    rules: Rules,
    product: Product,
    age: int,
    *,
    frequency: Frequency | None = None,
    required_riders: tuple[str, ...] = (),
) -> QuoteAvailability:
    if not can_purchase(product) and rates.illustrative:
        row = next((item for item in rates.illustrative.policies if item.id == product.doc_id), None)
        supported = bool(row and (row.kind, row.coverage, row.term_years) == (
            product.policy_type, product.coverage, product.term_years))
        eligible = 18 <= age <= 60 and (product.policy_type != "pure_term" or age + product.term_years <= rules.max_maturity_age)
        rated = supported and eligible and set(required_riders) <= rates.annual_riders.keys() & set(product.riders)
        missing = frequency is None or product.policy_type in {"health_indemnity", "ulip"}
        status = (QuoteAvailabilityStatus.ENQUIRY_ONLY if not supported else
                  QuoteAvailabilityStatus.INELIGIBLE if not eligible else
                  QuoteAvailabilityStatus.ENQUIRY_ONLY if not rated else
                  QuoteAvailabilityStatus.MISSING_DETAILS if missing else QuoteAvailabilityStatus.AVAILABLE)
        return QuoteAvailability(status=status, product_supports_quotation=supported,
            customer_eligible=eligible, configuration_rates_available=rated,
            missing_frequency=frequency is None and rated, required_riders=required_riders)
    term_product = product.policy_type == "pure_term"
    supported = term_product and product.term_years in rates.term_factors
    eligible = (
        (18 <= age <= 60 and age + product.term_years <= rules.max_maturity_age)
        if term_product
        else None
    )
    rated = (
        supported
        and any(band.minimum <= age <= band.maximum for band in rates.age_bands)
        and set(required_riders) <= (set(product.riders) & rates.annual_riders.keys())
    )
    if not supported:
        status = QuoteAvailabilityStatus.ENQUIRY_ONLY
    elif not eligible:
        status = QuoteAvailabilityStatus.INELIGIBLE
    elif not rated:
        status = QuoteAvailabilityStatus.ENQUIRY_ONLY
    elif frequency is None:
        status = QuoteAvailabilityStatus.MISSING_DETAILS
    else:
        status = QuoteAvailabilityStatus.AVAILABLE
    return QuoteAvailability(
        status=status,
        product_supports_quotation=supported,
        customer_eligible=eligible,
        configuration_rates_available=rated,
        missing_frequency=status == QuoteAvailabilityStatus.MISSING_DETAILS,
        required_riders=required_riders,
    )


def quote_options(rates: Rates, rules: Rules, product: Product, age: int) -> dict | None:
    if not quote_availability(rates, rules, product, age).can_request:
        return None
    return {
        "frequencies": [frequency.value for frequency in Frequency],
        "riders": sorted(rates.annual_riders.keys() & set(product.riders)),
    }


def price_quote(
    rates: Rates,
    rules: Rules,
    product: Product,
    request: QuoteInput,
    age: int,
    now: datetime,
    quote_id: str,
) -> Quote:
    if (
        product.policy_type != "pure_term"
        or product.doc_id != request.product_id
        or product.version != request.product_version
        or product.coverage != request.coverage
        or product.term_years != request.term_years
    ):
        raise BusinessError(
            "UNSUPPORTED_COMBINATION", "Choose a supported pure-term catalogue offer."
        )
    age_factor, term_factor = rate_factors(rates, request.term_years, age)
    if not set(request.riders) <= set(product.riders):
        raise BusinessError(
            "UNSUPPORTED_RIDER", "Choose a rider supported by the selected product."
        )
    if not set(request.riders) <= rates.annual_riders.keys():
        raise BusinessError("MISSING_RATE", MISSING_RATE_MESSAGE)
    riders = sum((rates.annual_riders[rider] for rider in request.riders), Decimal(0))
    annual = (
        Decimal(request.coverage) / 1000 * rates.per_thousand * age_factor * term_factor + riders
    )
    periodic = (
        annual if request.frequency == Frequency.ANNUAL else annual / 12 * rates.monthly_factor
    )
    return Quote(
        id=quote_id,
        request=request,
        rule_version=rules.version,
        rate_version=rates.version,
        age=age,
        age_factor=age_factor,
        term_factor=term_factor,
        base_rate=rates.per_thousand,
        annual_rider_total=riders,
        annual=annual.quantize(PAISE, rounding=ROUND_HALF_UP),
        installment=periodic.quantize(PAISE, rounding=ROUND_HALF_UP),
        expires_at=now + timedelta(hours=rules.quote_hours),
    )


def owned_profile(database, customer_id: str | None, owner: str):
    row = database.execute(
        "SELECT * FROM customers WHERE id=? AND owner_id=?", (customer_id, owner)
    ).fetchone()
    if row is None:
        raise BusinessError("PROFILE_REQUIRED", "Select or create an owned synthetic profile.")
    return row


def workflow_quote(database, row, quote_id: str):
    quote = database.execute(
        "SELECT * FROM quotes WHERE id=? AND workflow_id=? AND customer_id=?",
        (quote_id, row["id"], row["customer_id"]),
    ).fetchone()
    if quote is None:
        raise BusinessError("QUOTE_REQUIRED", "Request a quote for the current workflow.")
    return quote


def proposal_snapshot(database, row, *, allow_staged=False):
    version = database.execute(
        "SELECT * FROM proposal_versions WHERE workflow_id=? AND version=?",
        (row["id"], row["version"]),
    ).fetchone()
    if version is None:
        raise BusinessError("PROPOSAL_REQUIRED", "Create a current proposal first.")
    quote = workflow_quote(database, row, version["quote_id"])
    payload = json.loads(version["data"])
    if "capability" in payload:
        proposal = CategoryProposalSnapshot.model_validate(payload)
        capability = proposal.capability
        saved = database.execute(
            "SELECT data FROM lifecycle_capabilities WHERE policy_id=? AND catalogue_version=? ORDER BY rowid DESC LIMIT 1",
            (row["selection_id"], row["selection_version"]),
        ).fetchone()
        if not saved or Capability.model_validate_json(saved["data"]) != capability:
            raise BusinessError("CAPABILITY_UNAVAILABLE", "Use the current lifecycle mapping for this policy.")
        if proposal.quote_id != quote["id"] or proposal.quote != Quote.model_validate_json(quote["breakdown"]):
            raise BusinessError("STALE_QUOTE", "The quote must match the immutable category proposal.")
        if not capability.purchase_enabled and not allow_staged:
            raise BusinessError("QUOTE_ONLY", "This policy is unavailable for simulated purchase.")
        return proposal, quote
    require_purchase_quote(row, quote)
    return ProposalInput.model_validate(payload), quote


def require_purchase_quote(row, quote):
    if row["selection_id"] not in ONLINE_POLICIES or json.loads(quote["breakdown"]).get("rating"):
        raise BusinessError("QUOTE_ONLY", "This illustrative quote cannot be used to submit a proposal.")


def current_quote(database, row, quote_id, owner, now, *, allow_illustration=False):
    quote = workflow_quote(database, row, quote_id)
    latest = database.execute(
        "SELECT id FROM quotes WHERE workflow_id=? ORDER BY rowid DESC LIMIT 1", (row["id"],)
    ).fetchone()
    if latest["id"] != quote_id:
        raise BusinessError("STALE_QUOTE", "Use the latest quote for the current workflow.")
    profile = owned_profile(database, row["customer_id"], owner)
    if datetime.fromisoformat(quote["expires_at"]) <= now:
        raise BusinessError("QUOTE_EXPIRED", "The stored quote has expired. Request a new quote.")
    if quote["customer_revision"] != profile["revision"]:
        raise BusinessError("PROFILE_CHANGED", "Profile details changed. Request a new quote.")
    if not allow_illustration:
        require_purchase_quote(row, quote)
    return quote


class ProposalService:
    def __init__(self, actions: BusinessActions, rates: Rates, rules: Rules, catalogue):
        self.actions = actions
        self.repository = actions.repository
        self.rates = rates
        self.rules = rules
        self.catalogue = catalogue
        self.illustrations = RateRepository(rates, rules, getattr(catalogue, "products", None))
        self.capabilities = (
            CapabilityRegistry(rules.lifecycle, self.illustrations, catalogue.products)
            if rules.lifecycle and getattr(catalogue, "products", None) is not None else None
        )
        if self.capabilities is not None:
            self.capabilities.publish(self.repository)

    def select(self, token: str, event: CommandInput, command: Selection) -> dict:
        product = self.catalogue.product(command.product_id, command.product_version)

        def apply(database, owner):
            active = database.execute(
                "SELECT * FROM workflows WHERE thread_id=? ORDER BY rowid DESC LIMIT 1",
                (event.thread_id,),
            ).fetchone()
            profile = self.repository.registered_profile(database, event.thread_id, owner)
            if (
                active
                and not profile
                and State(active["status"])
                not in {State.ISSUED, State.CANCELLED, State.EXPIRED, State.REVERSED}
            ):
                raise BusinessError(
                    "ACTIVE_WORKFLOW", "Finish or cancel the current workflow first."
                )
            if command.request_quote:
                if not profile:
                    raise BusinessError(
                        "PROFILE_REQUIRED", "Register an owned profile for a quote."
                    )
                customer = CustomerInput.model_validate_json(profile["profile"])
                age = customer.age_on(self.actions.clock().date())
                availability = quote_availability(self.rates, self.rules, product, age)
                if not availability.can_request:
                    raise BusinessError("QUOTE_UNAVAILABLE", availability.status.value + ".")
                if (
                    active
                    and active["selection_id"] == product.doc_id
                    and State(active["status"])
                    not in QUOTE_STATES | {State.CANCELLED, State.EXPIRED, State.REVERSED}
                ):
                    raise BusinessError("QUOTE_STATE", "A quote cannot be requested at this stage.")
            if profile and command.result_version is not None:
                snapshot = database.execute(
                    "SELECT r.version, r.result FROM recommendation_results r JOIN preference_versions p "
                    "ON p.thread_id=r.thread_id AND p.version=r.version "
                    "WHERE r.thread_id=? AND p.customer_revision=? AND r.catalogue_version=? "
                    "AND p.version=(SELECT MAX(version) FROM preference_versions WHERE thread_id=?)",
                    (event.thread_id, profile["revision"], product.version, event.thread_id),
                ).fetchone()
                if (
                    not snapshot
                    or snapshot["version"] != command.result_version
                    or not any(
                        row["product"]["doc_id"] == product.doc_id
                        for row in json.loads(snapshot["result"])["products"]
                    )
                ):
                    raise BusinessError(
                        "STALE_RECOMMENDATION", "Choose from the current recommendation results."
                    )
            if profile and active:
                if (event.workflow_id, event.revision) != (active["id"], active["revision"]):
                    raise BusinessError(
                        "STALE_STATE", "Reload the current selection before changing it."
                    )
                stage = State(active["status"])
                if stage not in PREPAYMENT | {State.CANCELLED, State.EXPIRED, State.REVERSED}:
                    raise BusinessError(
                        "SELECTION_LOCKED", "Policy changes are unavailable at this purchase stage."
                    )
                if stage in PREPAYMENT:
                    if (
                        active["selection_id"] == product.doc_id
                        and active["selection_version"] == product.version
                    ):
                        return self._result(database, active["id"])
                    if active["version"] > 0 and (
                        not command.replace_confirmed or event.proposal_version != active["version"]
                    ):
                        raise BusinessError(
                            "REPLACEMENT_CONFIRMATION_REQUIRED",
                            "Confirm replacement of the current proposal before choosing another policy.",
                        )
                    self.repository.change_state(database, active, stage, State.CANCELLED)
            elif profile and event.workflow_id is not None:
                raise BusinessError(
                    "STALE_STATE", "Reload the current selection before changing it."
                )
            database.execute(
                "INSERT OR IGNORE INTO products VALUES (?, ?, ?)",
                (product.doc_id, product.version, product.model_dump_json()),
            )
            workflow = unique_id()
            database.execute(
                "INSERT INTO workflows(id,thread_id,status,selection_id,selection_version,customer_id)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    workflow,
                    event.thread_id,
                    State.PROFILE_PENDING,
                    product.doc_id,
                    product.version,
                    profile["id"] if profile else None,
                ),
            )
            if profile:
                version = database.execute(
                    "INSERT INTO policy_selections SELECT ?, COALESCE(MAX(version),0)+1, ?, ? "
                    "FROM policy_selections WHERE thread_id=? RETURNING version",
                    (event.thread_id, workflow, command.result_version, event.thread_id),
                ).fetchone()["version"]
                return {**self._result(database, workflow), "selection_version": version}
            return self._result(database, workflow)

        return self.actions.execute(token, event, "select", command, apply)

    def register(
        self, token: str, event: CommandInput, command: CustomerInput | ProfileLink
    ) -> dict:
        def apply(database, owner):
            registered = self.repository.registered_profile(database, event.thread_id, owner)
            if registered:
                if isinstance(command, ProfileLink) and command.customer_id == registered["id"]:
                    return {"customer_id": registered["id"]}
                raise BusinessError(
                    "ALREADY_REGISTERED", "This conversation already has a profile."
                )
            workflow = database.execute(
                "SELECT * FROM workflows WHERE thread_id=? ORDER BY rowid DESC LIMIT 1",
                (event.thread_id,),
            ).fetchone()
            existing_id = workflow["customer_id"] if workflow else None
            if isinstance(command, ProfileLink):
                customer_id = owned_profile(database, command.customer_id, owner)["id"]
                if existing_id and customer_id != existing_id:
                    raise BusinessError("PROFILE_STATE", "Recover the profile for this workflow.")
            elif existing_id:
                raise BusinessError("PROFILE_STATE", "Recover the profile for this workflow.")
            else:
                command.validate_dob(self.actions.clock().date())
                customer_id = unique_id()
                database.execute(
                    "INSERT INTO customers(id,owner_id,profile) VALUES (?, ?, ?)",
                    (customer_id, owner, command.model_dump_json()),
                )
            if workflow and not existing_id and workflow["status"] == State.PROFILE_PENDING:
                database.execute(
                    "UPDATE workflows SET customer_id=?,revision=revision+1 WHERE id=?",
                    (customer_id, workflow["id"]),
                )
            database.execute(
                "INSERT INTO thread_profiles VALUES (?, ?)", (event.thread_id, customer_id)
            )
            return {"customer_id": customer_id}

        return self.actions.execute(token, event, "register", command, apply)

    def profile(
        self, token: str, event: CommandInput, command: CustomerInput | ProfileLink
    ) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner) if event.workflow_id else None
            if row and row["status"] != State.PROFILE_PENDING:
                raise BusinessError("PROFILE_STATE", "A profile cannot be assigned in this state.")
            if isinstance(command, CustomerInput):
                command.validate_dob(self.actions.clock().date())
                customer_id = unique_id()
                database.execute(
                    "INSERT INTO customers(id,owner_id,profile) VALUES (?, ?, ?)",
                    (customer_id, owner, command.model_dump_json()),
                )
            else:
                customer_id = owned_profile(database, command.customer_id, owner)["id"]
            if row:
                database.execute(
                    "UPDATE workflows SET customer_id=?,revision=revision+1 WHERE id=?",
                    (customer_id, row["id"]),
                )
                return self._result(database, row["id"])
            return {"customer_id": customer_id}

        return self.actions.execute(token, event, "profile", command, apply)

    def update_profile(self, token: str, event: CommandInput, command: ProfileEdit) -> dict:
        def apply(database, owner):
            row = owned_profile(database, command.customer_id, owner)
            if command.expected_revision != row["revision"]:
                raise BusinessError("STALE_PROFILE", "Reload the synthetic profile before editing.")
            outstanding = database.execute(
                "SELECT 1 FROM workflows WHERE customer_id=? AND status IN "
                "('PAYMENT_PENDING','PAYMENT_UNKNOWN','ISSUANCE_PENDING','ISSUANCE_RECOVERY_PENDING')",
                (command.customer_id,),
            ).fetchone()
            if outstanding:
                raise BusinessError("PROFILE_IN_USE", "Finish the pending purchase before editing.")
            command.profile.validate_dob(self.actions.clock().date())
            database.execute(
                "UPDATE customers SET profile=?,revision=revision+1 WHERE id=?",
                (command.profile.model_dump_json(), command.customer_id),
            )
            states = tuple(sorted(PREPAYMENT))
            active = database.execute(
                f"SELECT w.* FROM workflows w JOIN thread_profiles r ON r.thread_id=w.thread_id "
                f"WHERE w.customer_id=? AND w.status IN ({','.join('?' for _ in states)})",
                (command.customer_id, *states),
            ).fetchall()
            for workflow in active:
                self.repository.change_state(
                    database, workflow, State(workflow["status"]), State.CANCELLED
                )
            return {
                "customer_id": command.customer_id,
                "profile_revision": row["revision"] + 1,
                "invalidated": len(active),
            }

        return self.actions.execute(token, event, "profile_edit", command, apply)

    def profiles(self, token: str, thread_id: str) -> list[dict]:
        owner = owner_digest(token)
        with self.repository.connection() as database:
            self.repository.require_thread(database, thread_id, owner)
            rows = database.execute(
                "SELECT id,profile,revision FROM customers WHERE owner_id=? ORDER BY rowid",
                (owner,),
            ).fetchall()
        results = []
        for row in rows:
            profile = CustomerInput.model_validate_json(row["profile"])
            results.append(
                {
                    "id": row["id"],
                    "revision": row["revision"],
                    "label": f"{profile.first_name[0]}*** {profile.last_name[0]}***",
                }
            )
        return results

    def active_quote(self, token: str, event: CommandInput) -> Quote | None:
        owner = owner_digest(token)
        with self.repository.read() as database:
            row = self.actions.workflow(database, event, owner)
            newest = database.execute(
                "SELECT id FROM quotes WHERE workflow_id=? ORDER BY rowid DESC LIMIT 1",
                (row["id"],),
            ).fetchone()
            if newest:
                try:
                    record = current_quote(
                        database, row, newest["id"], owner, self.actions.clock(), allow_illustration=True
                    )
                except BusinessError:
                    return None
                quote = Quote.model_validate_json(record["breakdown"])
                if quote.rating and self.rates.illustrative is None:
                    return None
                version = self.rates.illustrative.version if quote.rating else self.rates.version
                if quote.rate_version == version and quote.rule_version == self.rules.version:
                    return quote
        return None

    def quote_presentation(self, product, quote, dob):
        metadata = {"validity": HEALTH_NOTICE} if quote.validity_years else {}
        if quote.rating:
            if product.policy_type == "whole_life":
                metadata["coverage_end"] = anniversary(dob, 100).isoformat()
            if self.eligible_illustration(product, quote.rating.health_cover):
                metadata["purchase_available"] = True
        return metadata

    def eligible_illustration(self, product, health_cover=None):
        return bool(self.capabilities and not can_purchase(product)
                    and self.capabilities.resolve(product.doc_id, product.version).purchase_enabled
                    and (product.policy_type != "health_indemnity" or health_cover == "individual"))

    def quote(self, token: str, event: CommandInput, command: QuoteInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            state = State(row["status"])
            if state not in {
                State.PROFILE_PENDING,
                State.PROPOSAL_DRAFT,
                State.QUOTATION_READY,
                State.PROPOSAL_INELIGIBLE,
            }:
                raise BusinessError("QUOTE_STATE", "A quote cannot be requested at this stage.")
            product = self.catalogue.product(row["selection_id"], row["selection_version"])
            profile = owned_profile(database, row["customer_id"], owner)
            now = self.actions.clock()
            customer = CustomerInput.model_validate_json(profile["profile"])
            age = customer.age_on(now.date())
            if isinstance(command, IllustrativeQuoteInput):
                rated = self.illustrations.calculate(product, command, age)
                quote = Quote(
                    id=unique_id(), validity_years=1 if product.policy_type=="health_indemnity" else None, request=command, rule_version=self.rules.version,
                    rate_version=rated.rate_version, age=age, age_factor=rated.age_factor,
                    term_factor=rated.term_factor, base_rate=rated.base_rate,
                    annual_rider_total=rated.breakdown.annual_riders, annual=rated.annual,
                    installment=rated.installment, expires_at=now + timedelta(hours=self.rules.quote_hours),
                    rating=rated.breakdown,
                )
            else:
                quote = price_quote(self.rates, self.rules, product, command, age, now, unique_id())
                if age + product.term_years > self.rules.max_maturity_age:
                    raise BusinessError("QUOTE_INELIGIBLE", "The selected term exceeds the maturity age limit.")
                if not can_purchase(product):
                    raise BusinessError("QUOTE_ONLY", "Use the illustrative quotation inputs for this policy.")
            database.execute(
                "INSERT INTO quotes VALUES (?, ?, ?, ?, ?, ?)",
                (
                    quote.id,
                    row["id"],
                    profile["id"],
                    profile["revision"],
                    quote.expires_at.isoformat(),
                    quote.model_dump_json(),
                ),
            )
            if state != State.QUOTATION_READY:
                self.repository.change_state(database, row, state, State.QUOTATION_READY)
            else:
                database.execute(
                    "UPDATE workflows SET revision=revision+1 WHERE id=?", (row["id"],)
                )
            return {**self._result(database, row["id"]), "quote": quote.model_dump(mode="json"),
                    **self.quote_presentation(product, quote, customer.dob)}

        return self.actions.execute(token, event, "quote", command, apply)

    def proposal(self, token: str, event: CommandInput, command: ProposalInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            state = State(row["status"])
            if state not in {
                State.QUOTATION_READY,
                State.PROPOSAL_DRAFT,
                State.PROPOSAL_INELIGIBLE,
            }:
                raise BusinessError(
                    "PROPOSAL_STATE", "Use the current approval controls to modify."
                )
            if command.nominees:
                command.validate_nominees()
            now = self.actions.clock()
            typed = isinstance(command, CategoryProposalInput)
            record = current_quote(database, row, command.quote_id, owner, now, allow_illustration=typed)
            snapshot = self.category_proposal(database, row, record, command, owner) if typed else command
            new_version = row["version"] + 1
            database.execute(
                "INSERT INTO proposal_versions VALUES (?, ?, ?, ?)",
                (row["id"], new_version, command.quote_id, snapshot.model_dump_json()),
            )
            if state != State.PROPOSAL_DRAFT:
                self.repository.change_state(database, row, state, State.PROPOSAL_DRAFT)
            else:
                database.execute(
                    "UPDATE workflows SET revision=revision+1 WHERE id=?", (row["id"],)
                )
            database.execute(
                "UPDATE workflows SET version=?, expires_at=? WHERE id=?",
                (
                    new_version,
                    (now + timedelta(days=self.rules.proposal_days)).isoformat(),
                    row["id"],
                ),
            )
            return self._result(database, row["id"])

        return self.actions.execute(token, event, "proposal", command, apply)

    def category_proposal(self, database, row, record, command, owner):
        if self.capabilities is None:
            raise BusinessError("CAPABILITY_UNAVAILABLE", "This policy has no category proposal mapping.")
        capability = self.capabilities.resolve(row["selection_id"], row["selection_version"])
        if capability.kind != command.detail.category:
            raise BusinessError("PROPOSAL_CATEGORY", "Use the proposal form for the selected policy category.")
        if capability.policy_id in ONLINE_POLICIES:
            raise BusinessError("PROPOSAL_CATEGORY", "Use the existing pure-term proposal for this policy.")
        quote = Quote.model_validate_json(record["breakdown"])
        if (not quote.rating or quote.rating.strategy != capability.kind
                or quote.rate_version != capability.rate_version or quote.rule_version != self.rules.version
                or (quote.request.product_id, quote.request.product_version, quote.request.coverage, quote.request.term_years)
                != (capability.policy_id, capability.catalogue_version, capability.coverage, capability.term_years)):
            raise BusinessError("STALE_QUOTE", "Request a current quote for the selected policy and category.")
        if capability.kind == "health_indemnity" and quote.rating.health_cover != "individual":
            raise BusinessError("HEALTH_INDIVIDUAL", "Request an individual health quote before preparing a proposal.")
        if capability.kind in {"health_indemnity", "critical_illness"} and command.nominees:
            raise BusinessError("PROPOSAL_NOMINEES", "Use the insured profile for this policy.")
        end = None
        if capability.kind == "whole_life":
            profile = owned_profile(database, row["customer_id"], owner)
            end = anniversary(CustomerInput.model_validate_json(profile["profile"]).dob, 100)
        return CategoryProposalSnapshot(
            **command.model_dump(), capability=capability, quote=quote, coverage_end=end,
        )

    def cancel(self, token: str, event: CommandInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            self.repository.change_state(database, row, State(row["status"]), State.CANCELLED)
            return self._result(database, row["id"])

        return self.actions.execute(token, event, "cancel", None, apply)

    def expire(self, token: str, event: CommandInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            stage = State(row["status"])
            if stage not in PREPAYMENT or not self.is_expired(database, row):
                raise BusinessError("EXPIRY_STATE", "This workflow cannot be marked expired.")
            self.repository.change_state(database, row, stage, State.EXPIRED)
            return self._result(database, row["id"])

        return self.actions.execute(token, event, "expire", None, apply)

    def is_expired(self, database, row) -> bool:
        if State(row["status"]) not in PREPAYMENT:
            return False
        deadline = row["expires_at"]
        if not deadline and row["status"] == State.QUOTATION_READY:
            quote = database.execute(
                "SELECT expires_at FROM quotes WHERE workflow_id=? ORDER BY rowid DESC LIMIT 1",
                (row["id"],),
            ).fetchone()
            deadline = quote["expires_at"] if quote else None
        return bool(deadline and datetime.fromisoformat(deadline) <= self.actions.clock())

    @staticmethod
    def _result(database, workflow: str) -> dict:
        row = database.execute("SELECT * FROM workflows WHERE id=?", (workflow,)).fetchone()
        return workflow_result(row)

    def summary(self, token: str, event: CommandInput) -> dict:
        with self.repository.connection() as database:
            row = self.actions.workflow(database, event, owner_digest(token), stamped=False)
            proposal, quote = proposal_snapshot(database, row, allow_staged=True)
            decision = database.execute(
                "SELECT decision FROM underwriting WHERE workflow_id=? AND version=?",
                (row["id"], row["version"]),
            ).fetchone()
            return {
                **workflow_result(row),
                "quote": json.loads(quote["breakdown"]),
                "nominees": [
                    {"name": nominee.name[0] + "***", "share": str(nominee.share)}
                    for nominee in proposal.nominees
                ],
                "declarations_confirmed": proposal.declarations_confirmed,
                "requires_review": proposal.requires_review,
                "underwriting": json.loads(decision["decision"]) if decision else None,
                **({"category": proposal.detail.category, "coverage_end": proposal.coverage_end.isoformat()
                    if proposal.coverage_end else None} if isinstance(proposal, CategoryProposalSnapshot) else {}),
            }
