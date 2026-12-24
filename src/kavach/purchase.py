"""Durable mock payment with authorized attempts and explicit reconciliation."""

from collections.abc import Callable
from enum import StrEnum

from kavach.actions import BusinessActions, CommandInput, workflow_result
from kavach.approvals import assurance, gate_read
from kavach.domain import BusinessError, Contract, State
from kavach.proposal import Quote, workflow_quote
from kavach.repository import owner_digest, unique_id
from kavach.settings import Rules
from kavach.underwriting import Outcome


class PaymentMode(StrEnum):
    SUCCESS = "SUCCESS"
    FAIL_ALWAYS = "FAIL_ALWAYS"
    FAIL_ONCE = "FAIL_ONCE"
    TIMEOUT_BEFORE_COMMIT = "TIMEOUT_BEFORE_COMMIT"
    TIMEOUT_AFTER_COMMIT = "TIMEOUT_AFTER_COMMIT"
    DUPLICATE_REQUEST = "DUPLICATE_REQUEST"
    ISSUANCE_FAILURE = "ISSUANCE_FAILURE"


class PayInput(Contract):
    mode: PaymentMode = PaymentMode.SUCCESS
    retry: bool = False


def verify_authorizations(database, row, owner, now) -> Quote:
    decision, quote_id = assurance(database, row, owner, now)
    gates = gate_read(database, row)
    if decision.outcome != Outcome.ELIGIBLE and not (
        decision.outcome == Outcome.REFER_FOR_REVIEW and gates.get("REVIEW") == "approve"
    ):
        raise BusinessError("INELIGIBLE", "Payment requires current underwriting eligibility.")
    if tuple(gates.get(key) for key in ("G01", "G02", "G03")) != ("approve", "accept", "authorize"):
        raise BusinessError(
            "APPROVALS_REQUIRED", "All three approvals are required for mock payment."
        )
    record = workflow_quote(database, row, quote_id)
    quote = Quote.model_validate_json(record["breakdown"])
    if decision.quote is not None and decision.quote != quote:
        raise BusinessError("UNDERWRITING_REQUIRED", "Mock payment requires the quote assessed by underwriting.")
    return quote


class Purchase:
    def __init__(
        self, actions: BusinessActions, rules: Rules, *, fault: Callable[[str], None] | None = None
    ):
        self.actions = actions
        self.repository = actions.repository
        self.rules = rules
        self.fault = fault

    @staticmethod
    def _view(row, attempt) -> dict:
        return {
            **workflow_result(row),
            "payment_id": attempt["id"],
            "payment_status": attempt["status"],
            "attempt": attempt["attempt"],
            "amount_paise": attempt["amount_paise"],
            "currency": attempt["currency"],
            "receipt": attempt["receipt"] if attempt["status"] == "SUCCESS" else None,
        }

    def _reserve(self, token: str, event: CommandInput, command: PayInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            if event.proposal_version != row["version"]:
                raise BusinessError(
                    "STALE_VERSION", "Use the current proposal when authorizing payment."
                )
            expected = State.PAYMENT_FAILED if command.retry else State.PAYMENT_PENDING
            if row["status"] != expected:
                raise BusinessError(
                    "PAYMENT_STATE", "Payment is unavailable. Reconcile unknown results first."
                )
            quote = verify_authorizations(database, row, owner, self.actions.clock())
            previous = database.execute(
                "SELECT * FROM payments WHERE workflow_id=? ORDER BY attempt DESC LIMIT 1",
                (row["id"],),
            ).fetchone()
            if previous and (not command.retry or previous["status"] != "FAILED"):
                raise BusinessError(
                    "ATTEMPT_EXISTS", "This authorization already has a payment attempt."
                )
            if command.retry and previous is None:
                raise BusinessError("NO_ATTEMPT", "No previous failure can be retried.")
            attempt = previous["attempt"] + 1 if previous else 1
            if attempt > self.rules.payment_attempts:
                raise BusinessError(
                    "ATTEMPT_LIMIT", "The authorized mock payment limit was reached."
                )
            if command.retry:
                self.repository.change_state(database, row, expected, State.PAYMENT_PENDING)
            payment_id = unique_id()
            database.execute(
                "INSERT INTO payments(id,workflow_id,version,attempt,event_id,amount_paise,"
                "currency,mode,status) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    payment_id,
                    row["id"],
                    row["version"],
                    attempt,
                    event.id,
                    int(quote.installment * 100),
                    quote.currency,
                    command.mode,
                    "STARTED",
                ),
            )
            return {"workflow_id": row["id"], "payment_id": payment_id}

        return self.actions.execute(token, event, "payment_attempt", command, apply)

    def _mock_commit(self, database, payment):
        mode = PaymentMode(payment["mode"])
        if mode == PaymentMode.TIMEOUT_BEFORE_COMMIT:
            return
        fails = mode == PaymentMode.FAIL_ALWAYS or (
            mode == PaymentMode.FAIL_ONCE and payment["attempt"] == 1
        )
        database.execute(
            "UPDATE payments SET provider_outcome=?, receipt=? WHERE id=? AND provider_outcome IS NULL",
            (
                "FAILED" if fails else "SUCCESS",
                None if fails else "MOCK-" + payment["id"],
                payment["id"],
            ),
        )

    def _pay_attempt(self, token: str, thread: str, workflow: str, payment_id: str):
        owner = owner_digest(token)
        with self.repository.write() as database:
            row = self.repository.owned_workflow(database, workflow, owner)
            if row["thread_id"] != thread:
                raise BusinessError("OWNERSHIP", "The payment is unavailable.")
            payment = self._get_payment(database, workflow, payment_id)
            if payment["status"] == "STARTED":
                if row["status"] != State.PAYMENT_PENDING or row["version"] != payment["version"]:
                    raise BusinessError(
                        "PAYMENT_STATE", "The reserved mock payment is no longer current."
                    )
                self._mock_commit(database, payment)
                if payment["mode"] == PaymentMode.DUPLICATE_REQUEST:
                    self._mock_commit(database, payment)
        if self.fault:
            self.fault("provider_commit")
        with self.repository.write() as database:
            row = self.repository.owned_workflow(database, workflow, owner)
            payment = self._get_payment(database, workflow, payment_id)
            if payment["status"] == "STARTED":
                mode = PaymentMode(payment["mode"])
                outcome = (
                    "UNKNOWN"
                    if mode
                    in {
                        PaymentMode.TIMEOUT_BEFORE_COMMIT,
                        PaymentMode.TIMEOUT_AFTER_COMMIT,
                    }
                    else payment["provider_outcome"]
                )
                row, payment = self._record(database, row, payment, outcome)
            return self._view(row, payment)

    def pay(self, token: str, event: CommandInput, command: PayInput) -> dict:
        reserved = self._reserve(token, event, command)
        return self._pay_attempt(
            token, event.thread_id, reserved["workflow_id"], reserved["payment_id"]
        )

    def recover(self, token: str, thread: str, workflow: str) -> dict:
        with self.repository.connection() as database:
            row = self.repository.owned_workflow(database, workflow, owner_digest(token))
            if row["thread_id"] != thread:
                raise BusinessError("OWNERSHIP", "The payment is unavailable.")
            record = database.execute(
                "SELECT id FROM payments WHERE workflow_id=? ORDER BY attempt DESC LIMIT 1",
                (workflow,),
            ).fetchone()
            if record is None:
                raise BusinessError("NO_ATTEMPT", "No mock payment has been made.")
        return self._pay_attempt(token, thread, workflow, record["id"])

    def reconcile(self, token: str, event: CommandInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            if row["status"] != State.PAYMENT_UNKNOWN:
                raise BusinessError(
                    "RECONCILIATION_STATE", "No unknown mock payment requires reconciliation."
                )
            payment = database.execute(
                "SELECT * FROM payments WHERE workflow_id=? AND version=? AND status='UNKNOWN'",
                (row["id"], row["version"]),
            ).fetchone()
            if payment is None:
                raise BusinessError("NO_ATTEMPT", "The unknown attempt is unavailable.")
            current, final = self._record(
                database, row, payment, payment["provider_outcome"] or "FAILED"
            )
            return self._view(current, final)

        return self.actions.execute(token, event, "payment_reconcile", None, apply)

    def _record(self, database, row, payment, outcome):
        target = {
            "SUCCESS": State.ISSUANCE_PENDING,
            "FAILED": State.PAYMENT_FAILED,
            "UNKNOWN": State.PAYMENT_UNKNOWN,
        }[outcome]
        self.repository.change_state(database, row, State(row["status"]), target)
        database.execute("UPDATE payments SET status=? WHERE id=?", (outcome, payment["id"]))
        current = database.execute("SELECT * FROM workflows WHERE id=?", (row["id"],)).fetchone()
        return current, self._get_payment(database, row["id"], payment["id"])

    @staticmethod
    def _get_payment(database, workflow, payment):
        row = database.execute(
            "SELECT * FROM payments WHERE id=? AND workflow_id=?", (payment, workflow)
        ).fetchone()
        if row is None:
            raise BusinessError("NO_ATTEMPT", "No mock payment has been made.")
        return row
