"""Synthetic customer, quote and proposal operations."""

import json
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal

from kavach.actions import BusinessActions, CommandInput, workflow_result
from kavach.domain import (
    BusinessError,
    Contract,
    CustomerInput,
    Frequency,
    Identifier,
    Product,
    ProposalInput,
    QuoteInput,
    State,
)
from kavach.repository import owner_digest, unique_id
from kavach.settings import Rates, Rules
from kavach.transitions import PREPAYMENT

PAISE = Decimal("0.01")


class Quote(Contract):
    id: Identifier
    request: QuoteInput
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


class Selection(Contract):
    product_id: Identifier
    product_version: Identifier


class ProfileLink(Contract):
    customer_id: Identifier


class ProfileEdit(Contract):
    customer_id: Identifier
    expected_revision: int
    profile: CustomerInput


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
    age_factor = next(
        (band.factor for band in rates.age_bands if band.minimum <= age <= band.maximum), None
    )
    term_factor = rates.term_factors.get(request.term_years)
    if age_factor is None or term_factor is None:
        raise BusinessError(
            "MISSING_RATE", "The catalogue selection has no supported synthetic rate."
        )
    allowed = rates.annual_riders.keys() & set(product.riders)
    if not set(request.riders) <= allowed:
        raise BusinessError(
            "UNSUPPORTED_RIDER", "Choose a rider supported by the selected product."
        )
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


def proposal_snapshot(database, row):
    version = database.execute(
        "SELECT * FROM proposal_versions WHERE workflow_id=? AND version=?",
        (row["id"], row["version"]),
    ).fetchone()
    if version is None:
        raise BusinessError("PROPOSAL_REQUIRED", "Create a current proposal first.")
    quote = workflow_quote(database, row, version["quote_id"])
    return ProposalInput.model_validate_json(version["data"]), quote


def current_quote(database, row, quote_id, owner, now):
    quote = workflow_quote(database, row, quote_id)
    profile = owned_profile(database, row["customer_id"], owner)
    if datetime.fromisoformat(quote["expires_at"]) <= now:
        raise BusinessError("QUOTE_EXPIRED", "The stored quote has expired. Request a new quote.")
    if quote["customer_revision"] != profile["revision"]:
        raise BusinessError("PROFILE_CHANGED", "Profile details changed. Request a new quote.")
    return quote


class ProposalService:
    def __init__(self, actions: BusinessActions, rates: Rates, rules: Rules, catalogue):
        self.actions = actions
        self.repository = actions.repository
        self.rates = rates
        self.rules = rules
        self.catalogue = catalogue

    def select(self, token: str, event: CommandInput, command: Selection) -> dict:
        product = self.catalogue.product(command.product_id, command.product_version)

        def apply(database, _owner):
            active = database.execute(
                "SELECT 1 FROM workflows WHERE thread_id=? "
                "AND status NOT IN ('ISSUED', 'CANCELLED', 'EXPIRED', 'REVERSED')",
                (event.thread_id,),
            ).fetchone()
            if active:
                raise BusinessError(
                    "ACTIVE_WORKFLOW", "Finish or cancel the current workflow first."
                )
            database.execute(
                "INSERT OR IGNORE INTO products VALUES (?, ?, ?)",
                (product.doc_id, product.version, product.model_dump_json()),
            )
            workflow = unique_id()
            database.execute(
                "INSERT INTO workflows(id,thread_id,status,selection_id,selection_version)"
                " VALUES (?, ?, ?, ?, ?)",
                (workflow, event.thread_id, State.PROFILE_PENDING, product.doc_id, product.version),
            )
            return self._result(database, workflow)

        return self.actions.execute(token, event, "select", command, apply)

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
            return {"customer_id": command.customer_id, "profile_revision": row["revision"] + 1}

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
            age = CustomerInput.model_validate_json(profile["profile"]).age_on(now.date())
            quote = price_quote(self.rates, self.rules, product, command, age, now, unique_id())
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
            return {**self._result(database, row["id"]), "quote": quote.model_dump(mode="json")}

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
            current_quote(database, row, command.quote_id, owner, now)
            new_version = row["version"] + 1
            database.execute(
                "INSERT INTO proposal_versions VALUES (?, ?, ?, ?)",
                (row["id"], new_version, command.quote_id, command.model_dump_json()),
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
            proposal, quote = proposal_snapshot(database, row)
            return {
                **workflow_result(row),
                "quote": json.loads(quote["breakdown"]),
                "nominees": [
                    {"name": nominee.name[0] + "***", "share": str(nominee.share)}
                    for nominee in proposal.nominees
                ],
                "declarations_confirmed": proposal.declarations_confirmed,
                "requires_review": proposal.requires_review,
            }
