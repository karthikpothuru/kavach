"""Authorized, provider-free query service for the reviewer portal."""

from datetime import date, datetime
import json
from typing import Literal

from pydantic import Field, field_validator, model_validator

from insurance_poc.guardrails import trusted_source_text
from kavach.approvals import ApprovalFlow, assurance
from kavach.actions import BusinessActions
from kavach.domain import BusinessError, Contract, Identifier, Product, ProposalInput
from kavach.graph import WorkflowGraphs
from kavach.observability import TraceLog
from kavach.proposal import CategoryProposalSnapshot, Quote
from kavach.repository import BusinessRepository
from kavach.review_auth import ReviewerAuth
from kavach.review_lock import review_lock
from kavach.review_store import REVIEW_PROJECTION, ReviewStore
from kavach.runtime_paths import runtime_path
from kavach.telemetry import configure
from kavach.underwriting import Outcome

REASONS = ("Manual referral", "Coverage threshold")


def safe_review_text(value: str) -> str:
    value = " ".join(value.split())
    if (
        not trusted_source_text(value)
        or (value and not value.isprintable())
        or any(symbol in value for symbol in "<>")
    ):
        raise ValueError("Use plain insurance text without private details or instructions.")
    return value


class ReviewDecision(Contract):
    review_id: Identifier
    version: int = Field(ge=1)
    round: int = Field(ge=1)
    event_id: Identifier
    action: Literal["approve", "reject", "request_info"]
    remarks: str = Field(default="", max_length=1000, repr=False)

    @field_validator("remarks")
    @classmethod
    def clean_remarks(cls, value):
        return safe_review_text(value)

    @model_validator(mode="after")
    def require_remarks(self):
        if self.action != "approve" and not self.remarks:
            raise ValueError("Enter a reason or question for this decision.")
        return self


class ReviewerService:
    def __init__(self, runtime, auth=None, flow=None):
        self.runtime = runtime_path(runtime)
        self.auth = auth or ReviewerAuth()
        self.repo = BusinessRepository(self.runtime / "kavach_business.db")
        self.store = ReviewStore(self.repo)
        self.trace = TraceLog(self.runtime / "execution.jsonl", database=self.repo.path)
        self.graphs = None
        if flow is None:
            self.graphs = WorkflowGraphs(self.runtime / "kavach_checkpoints.db", {})
            flow = ApprovalFlow(BusinessActions(self.repo), self.graphs.saver)
        elif flow.repo.path.resolve() != self.repo.path:
            raise BusinessError(
                "RUNTIME_ISOLATION", "The review store and checkpoint must share one runtime."
            )
        self.flow = flow
        self.trace.telemetry = configure(runtime=self.runtime)

    def close(self):
        self.trace.close()
        if self.graphs is not None:
            self.graphs.close()

    def submit(self, session, raw):
        principal = self.auth.require(session)
        decision = ReviewDecision.model_validate(raw)
        with review_lock(self.runtime):
            with self.repo.write() as database:
                receipt = self._record(database, principal, decision)
            if receipt["status"] == "applying":
                return self._apply(decision.review_id)
            return receipt

    def retry(self, session, review_id):
        self.auth.require(session)
        with review_lock(self.runtime):
            with self.repo.read() as database:
                row = self.store.get(database, review_id)
            if row is not None and row["status"] == "pending":
                self.flow.restore_referral_interrupt(review_id)
                return self._card(row)
            return self._apply(review_id)

    def _apply(self, review_id):
        from sqlite3 import OperationalError

        with self.repo.write() as database:
            row = self.store.get(database, review_id)
            if row is None:
                raise BusinessError("REVIEW_UNAVAILABLE", "This review is unavailable.")
            if row["apply_status"] != "PENDING":
                return self._card(row)
            database.execute(
                "UPDATE review_intents SET attempts=attempts+1,updated_at=? WHERE event_id=?",
                (self.flow.actions.clock().isoformat(), row["event_id"]),
            )
        status = "APPLIED"
        try:
            self.flow.apply_review_intent(review_id)
        except (OperationalError, TimeoutError):
            status = "PENDING"
        except BusinessError as error:
            status = "PENDING" if error.code == "REVIEW_CHECKPOINT" else "CONFLICT"
        with self.repo.write() as database:
            database.execute(
                "UPDATE review_intents SET status=?,updated_at=? WHERE event_id=? AND status='PENDING'",
                (status, self.flow.actions.clock().isoformat(), row["event_id"]),
            )
            updated = self._card(self.store.get(database, review_id))
        wait = datetime.fromisoformat(row["decided_at"]) - datetime.fromisoformat(
            row["submitted_at"]
        )
        self.trace.event(
            row["thread_id"],
            row["event_id"],
            "underwriting",
            "review_apply",
            "reconciliation",
            "ok" if status == "APPLIED" else "rejected" if status == "CONFLICT" else "started",
            workflow=row["workflow_id"],
            outcome=row["action"].upper(),
            state=status,
            proposal_version=row["version"],
            review_round=row["round"],
            human_wait_ms=max(0, wait.total_seconds() * 1000),
        )
        return updated

    def _record(self, database, principal, decision):
        row = self.store.get(database, decision.review_id)
        if row is None:
            raise BusinessError("REVIEW_UNAVAILABLE", "This review is unavailable.")
        if (row["version"], row["round"]) != (decision.version, decision.round):
            raise BusinessError("REVIEW_STALE", "Reload the current review before deciding.")
        if row["event_id"] == decision.event_id:
            if (row["action"], row["remarks"]) != (decision.action, decision.remarks):
                raise BusinessError(
                    "EVENT_REPLAY", "This decision identifier has already been used."
                )
            return self._card(row)
        if row["status"] != "pending":
            raise BusinessError("REVIEW_STALE", "Reload the current review before deciding.")
        used = database.execute(
            "SELECT id FROM events WHERE id=? UNION ALL SELECT event_id FROM review_decisions WHERE event_id=?",
            (decision.event_id, decision.event_id),
        ).fetchone()
        if used:
            raise BusinessError("EVENT_REPLAY", "This decision identifier has already been used.")
        workflow = self.repo.owned_workflow(database, row["workflow_id"], row["owner_id"])
        now = self.flow.actions.clock()
        current, _ = assurance(database, workflow, row["owner_id"], now)
        if current.outcome != Outcome.REFER_FOR_REVIEW:
            raise BusinessError("INELIGIBLE", "The proposal has no current eligible referral.")
        gate = self.flow.referral_interrupt(row["thread_id"], row["workflow_id"])
        if gate is None:
            self.flow.restore_referral_interrupt(row["id"])
            gate = self.flow.referral_interrupt(row["thread_id"], row["workflow_id"])
        if not gate or (gate["proposal_version"], gate["revision"]) != (
            row["version"],
            row["revision"],
        ):
            raise BusinessError(
                "REVIEW_CHECKPOINT", "The referral is waiting for its review checkpoint."
            )
        database.execute(
            "INSERT INTO review_decisions VALUES (?,?,?,?,?,?,?,?)",
            (
                decision.event_id,
                row["id"],
                decision.action,
                decision.remarks,
                principal,
                gate["interrupt_id"],
                gate["opened_at"],
                now.isoformat(),
            ),
        )
        database.execute(
            "INSERT INTO review_intents(event_id,updated_at) VALUES (?,?)",
            (decision.event_id, now.isoformat()),
        )
        return self._card(self.store.get(database, row["id"]))

    @staticmethod
    def _card(row):
        return {
            "id": row["id"],
            "proposal": row["workflow_id"],
            "customer": row["customer_id"][:8],
            "policy": row["product_id"],
            "coverage": row["coverage"],
            "age": row["age"],
            "reason": row["reason"],
            "round": row["round"],
            "version": row["version"],
            "submitted": row["submitted_at"],
            "status": row["status"],
        }

    def summary(self, session):
        self.auth.require(session)
        with self.repo.read() as database:
            rows = database.execute(
                f"WITH review AS ({REVIEW_PROJECTION}) "
                "SELECT status, count(*) AS total FROM review "
                "WHERE status IN ('pending','approve','reject','request_info') GROUP BY status"
            ).fetchall()
        totals = {row["status"]: row["total"] for row in rows}
        return {
            status: totals.get(status, 0)
            for status in ("pending", "approve", "reject", "request_info")
        }

    def queue(
        self, session, *, history=False, search="", reason=None, since: date | None = None, page=0
    ):
        self.auth.require(session)
        if (
            not isinstance(search, str)
            or len(search) > 100
            or reason not in (None, *REASONS)
            or not 0 <= page <= 1000
        ):
            raise BusinessError("REVIEW_FILTER", "Check the review search and filters.")
        allowed = (
            "status NOT IN ('pending','applying')"
            if history
            else "status IN ('pending','applying')"
        )
        with self.repo.connection() as database:
            rows = database.execute(
                f"WITH review AS ({REVIEW_PROJECTION}) SELECT * FROM review WHERE {allowed} "
                "AND (instr(lower(workflow_id),lower(?)) OR instr(lower(substr(customer_id,1,8)),lower(?)) "
                "OR instr(lower(product_id),lower(?))) AND (? IS NULL OR reason=?) "
                "AND (? IS NULL OR submitted_at>=?) ORDER BY submitted_at,id LIMIT 51 OFFSET ?",
                (
                    search,
                    search,
                    search,
                    reason,
                    reason,
                    since.isoformat() if since else None,
                    since.isoformat() if since else None,
                    page * 50,
                ),
            ).fetchall()
            count = database.execute(
                f"WITH review AS ({REVIEW_PROJECTION}) SELECT count(*) FROM review WHERE {allowed}"
            ).fetchone()[0]
        return {
            "items": [self._card(row) for row in rows[:50]],
            "more": len(rows) > 50,
            "total": count,
        }

    def detail(self, session, review_id):
        self.auth.require(session)
        with self.repo.read() as database:
            row = self.store.get(database, review_id)
            if row is None:
                raise BusinessError("REVIEW_UNAVAILABLE", "This review is unavailable.")
            record = database.execute(
                "SELECT p.data AS proposal, q.breakdown, u.decision, pr.data AS product "
                "FROM proposal_versions p JOIN quotes q ON q.id=p.quote_id "
                "JOIN underwriting u ON u.workflow_id=p.workflow_id AND u.version=p.version "
                "JOIN products pr ON pr.id=json_extract(q.breakdown,'$.request.product_id') "
                "AND pr.version=json_extract(q.breakdown,'$.request.product_version') "
                "WHERE p.workflow_id=? AND p.version=?",
                (row["workflow_id"], row["version"]),
            ).fetchone()
            previous = database.execute(
                "SELECT r.round,d.remarks,s.text AS response FROM review_requests r "
                "JOIN review_decisions d ON d.review_id=r.id "
                "LEFT JOIN review_responses s ON s.review_id=r.id "
                "WHERE r.workflow_id=? AND r.round<? AND d.action='request_info' ORDER BY r.round",
                (row["workflow_id"], row["round"]),
            ).fetchall()
        if record is None:
            raise BusinessError("REVIEW_UNAVAILABLE", "Proposal details are unavailable.")
        product = Product.model_validate_json(record["product"])
        quote = Quote.model_validate_json(record["breakdown"])
        persisted = json.loads(record["proposal"])
        category = CategoryProposalSnapshot.model_validate(persisted) if "capability" in persisted else None
        proposal = category or ProposalInput.model_validate(persisted)
        rules = json.loads(record["decision"])
        return self._card(row) | {
            "insurer": product.insurer,
            "coverage": quote.request.coverage,
            "term": quote.request.term_years,
            "age": quote.age,
            "currency": quote.currency,
            "premium": str(quote.installment),
            "frequency": quote.request.frequency,
            "riders": quote.request.riders,
            "nominees": len(proposal.nominees),
            "rules_version": rules["ruleset"],
            "rules": [
                {"Rule": item["id"], "Result": item["status"], "Reason": item["reason"]}
                for item in rules["results"]
            ],
            "outcome": rules["outcome"],
            "remarks": row["remarks"],
            "principal": row["principal"],
            "decided_at": row["decided_at"],
            "previous": [dict(item) for item in previous],
            **({"category": category.capability.kind, "rating": quote.rating.model_dump(mode="json"),
                "coverage_end": category.coverage_end.isoformat() if category.coverage_end else None}
               if category and quote.rating else {}),
        }
