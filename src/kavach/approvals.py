"""Durable LangGraph gates with validated customer and synthetic reviewer events."""

from dataclasses import dataclass
from datetime import datetime
from secrets import compare_digest
from threading import RLock
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import Field

from kavach.actions import BusinessActions, CommandInput, workflow_result
from kavach.domain import BusinessError, Contract, Identifier, State
from kavach.proposal import current_quote, proposal_snapshot
from kavach.repository import owner_digest
from kavach.underwriting import Decision, Outcome

Gate = Literal["REVIEW", "G01", "G02", "G03"]
GATE_STATES = {
    "REVIEW": State.REVIEW_PENDING,
    "G01": State.PROPOSAL_APPROVAL_PENDING,
    "G02": State.CONSENT_PENDING,
    "G03": State.PURCHASE_CONFIRMATION_PENDING,
}
ACTIONS = {
    "REVIEW": {"approve", "reject"},
    "G01": {"approve", "modify", "cancel"},
    "G02": {"accept", "decline"},
    "G03": {"authorize", "cancel"},
}
ADVANCING_ACTIONS = frozenset({"approve", "accept", "authorize"})
BY_STATE = {state: gate for gate, state in GATE_STATES.items()}


class GateNotice(Contract):
    gate: Gate
    thread_id: Identifier
    workflow_id: Identifier
    proposal_version: int = Field(ge=1)
    revision: int = Field(ge=1)
    opened_at: str


class GateEvent(GateNotice):
    event_id: Identifier
    interrupt_id: Identifier
    action: Literal["approve", "reject", "modify", "cancel", "accept", "decline", "authorize"]


@dataclass(frozen=True)
class Actor:
    token: str
    reviewer_key: str | None = None


class GateFrame(TypedDict, total=False):
    thread_id: str
    workflow_id: str
    pending: dict | None
    event: dict | None
    result: dict | None


def assurance(database, row, owner: str, now: datetime) -> tuple[Decision, str]:
    if not row["expires_at"] or datetime.fromisoformat(row["expires_at"]) <= now:
        raise BusinessError("PROPOSAL_EXPIRED", "The proposal is expired.")
    _, quote = proposal_snapshot(database, row)
    current_quote(database, row, quote["id"], owner, now)
    decision = database.execute(
        "SELECT decision FROM underwriting WHERE workflow_id=? AND version=?",
        (row["id"], row["version"]),
    ).fetchone()
    if decision is None:
        raise BusinessError("UNDERWRITING_REQUIRED", "Underwriting must complete first.")
    return Decision.model_validate_json(decision["decision"]), quote["id"]


def gate_read(database, row) -> dict[str, str]:
    return dict(
        database.execute(
            "SELECT gate,action FROM approvals WHERE workflow_id=? AND version=?",
            (row["id"], row["version"]),
        ).fetchall()
    )


class ApprovalFlow:
    def __init__(
        self,
        actions: BusinessActions,
        saver,
        *,
        reviewer_key: str | None = None,
        steps: int = 30,
        timeout: int = 180,
    ):
        self.actions = actions
        self.repo = actions.repository
        self.reviewer_digest = owner_digest(reviewer_key) if reviewer_key else None
        self.steps = steps
        self.lock = RLock()
        graph = StateGraph(GateFrame, context_schema=Actor)
        graph.add_node("inspect_gate", self._inspect)
        graph.add_node("wait_for_human", self._wait)
        graph.add_node("commit_decision", self._commit)
        graph.add_edge(START, "inspect_gate")
        graph.add_conditional_edges(
            "inspect_gate",
            lambda state: "wait" if state.get("pending") else "stop",
            {"wait": "wait_for_human", "stop": END},
        )
        graph.add_edge("wait_for_human", "commit_decision")
        graph.add_edge("commit_decision", "inspect_gate")
        self.graph = graph.compile(checkpointer=saver)
        self.graph.step_timeout = timeout

    def _config(self, thread: str) -> dict:
        return {"configurable": {"thread_id": thread}, "recursion_limit": self.steps}

    def _owned(self, database, thread: str, workflow: str, actor: Actor):
        owner = owner_digest(actor.token)
        self.repo.require_thread(database, thread, owner)
        row = self.repo.owned_workflow(database, workflow, owner)
        if row["thread_id"] != thread:
            raise BusinessError("OWNERSHIP", "The approval workflow is unavailable.")
        return row

    def _inspect(self, frame: GateFrame, runtime: Runtime[Actor]) -> GateFrame:
        with self.repo.connection() as database:
            row = self._owned(database, frame["thread_id"], frame["workflow_id"], runtime.context)
            gate = BY_STATE.get(State(row["status"]))
            pending = (
                GateNotice(
                    gate=gate,
                    thread_id=row["thread_id"],
                    workflow_id=row["id"],
                    proposal_version=row["version"],
                    revision=row["revision"],
                    opened_at=self.actions.clock().isoformat(),
                ).model_dump()
                if gate
                else None
            )
            return {"pending": pending, "result": workflow_result(row)}

    @staticmethod
    def _wait(frame: GateFrame) -> GateFrame:
        decision = interrupt(frame["pending"])
        return {"event": GateEvent.model_validate(decision).model_dump()}

    def _reviewer(self, event: GateEvent, actor: Actor):
        if event.gate == "REVIEW" and (
            not self.reviewer_digest
            or not actor.reviewer_key
            or not compare_digest(self.reviewer_digest, owner_digest(actor.reviewer_key))
        ):
            raise BusinessError("REVIEWER_REQUIRED", "Use an authorized synthetic reviewer.")

    def _commit(self, frame: GateFrame, runtime: Runtime[Actor]) -> GateFrame:
        event = GateEvent.model_validate(frame["event"])
        actor = runtime.context
        self._reviewer(event, actor)
        command = CommandInput(
            id=event.event_id,
            thread_id=event.thread_id,
            workflow_id=event.workflow_id,
            revision=event.revision,
            proposal_version=event.proposal_version,
        )

        def apply(database, owner):
            row = self.actions.workflow(database, command, owner)
            if row["status"] != GATE_STATES[event.gate] or event.action not in ACTIONS[event.gate]:
                raise BusinessError("INVALID_GATE", "The decision is invalid for this gate.")
            previous = gate_read(database, row)
            if event.action in ADVANCING_ACTIONS:
                decision, _ = assurance(database, row, owner, self.actions.clock())
                if event.gate == "REVIEW":
                    valid = decision.outcome == Outcome.REFER_FOR_REVIEW
                else:
                    valid = decision.outcome == Outcome.ELIGIBLE or (
                        decision.outcome == Outcome.REFER_FOR_REVIEW
                        and previous.get("REVIEW") == "approve"
                    )
                if not valid:
                    raise BusinessError(
                        "INELIGIBLE", "The proposal has no approvable underwriting result."
                    )
            if event.gate in {"G02", "G03"} and previous.get("G01") != "approve":
                raise BusinessError("MISSING_APPROVAL", "Approve the current proposal first.")
            if event.gate == "G03" and previous.get("G02") != "accept":
                raise BusinessError("MISSING_CONSENT", "Record current consent first.")
            database.execute(
                "INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row["id"],
                    row["version"],
                    event.gate,
                    event.interrupt_id,
                    "synthetic-reviewer" if event.gate == "REVIEW" else owner,
                    event.event_id,
                    event.action,
                    self.actions.clock().isoformat(),
                ),
            )
            current = State(row["status"])
            target = {
                ("REVIEW", "approve"): State.PROPOSAL_APPROVAL_PENDING,
                ("REVIEW", "reject"): State.PROPOSAL_INELIGIBLE,
                ("G01", "approve"): State.PROPOSAL_APPROVED,
                ("G01", "modify"): State.PROPOSAL_DRAFT,
                ("G01", "cancel"): State.CANCELLED,
                ("G02", "accept"): State.PURCHASE_CONFIRMATION_PENDING,
                ("G02", "decline"): State.CANCELLED,
                ("G03", "authorize"): State.PAYMENT_PENDING,
                ("G03", "cancel"): State.CANCELLED,
            }[event.gate, event.action]
            self.repo.change_state(database, row, current, target)
            active = self.actions.workflow(database, command, owner, stamped=False)
            if target == State.PROPOSAL_APPROVED:
                self.repo.change_state(database, active, target, State.CONSENT_PENDING)
                active = self.actions.workflow(database, command, owner, stamped=False)
            return workflow_result(active)

        result = self.actions.execute(actor.token, command, "approval", event, apply)
        return {"result": result, "event": None}

    def _pending(self, thread: str):
        snapshot = self.graph.get_state(self._config(thread))
        return tuple(item for task in snapshot.tasks for item in task.interrupts)

    def pending(self, token: str, thread: str, workflow: str) -> dict | None:
        with self.repo.connection() as database:
            self._owned(database, thread, workflow, Actor(token))
        pauses = self._pending(thread)
        if not pauses or pauses[0].value["workflow_id"] != workflow:
            return None
        return {**pauses[0].value, "interrupt_id": pauses[0].id}

    def recover(self, actor: Actor, thread: str, workflow: str) -> dict | None:
        """Resume checkpoint work whose decision already exists in the business ledger."""
        with self.lock:
            config = self._config(thread)
            pending = self.pending(actor.token, thread, workflow)
            snapshot = self.graph.get_state(config)
            if snapshot.values.get("workflow_id") != workflow:
                return None
            if pending:
                with self.repo.connection() as database:
                    stored = database.execute(
                        "SELECT event_id,action FROM approvals WHERE workflow_id=? "
                        "AND version=? AND interrupt_id=?",
                        (workflow, pending["proposal_version"], pending["interrupt_id"]),
                    ).fetchone()
                if stored is None:
                    return pending
                event = GateEvent.model_validate({**pending, **dict(stored)})
                self._reviewer(event, actor)
                self.graph.invoke(
                    Command(resume={event.interrupt_id: event.model_dump()}),
                    config,
                    context=actor,
                )
            elif snapshot.next:
                self.graph.invoke(None, config, context=actor)
            return self.pending(actor.token, thread, workflow)

    def start(self, token: str, thread: str, workflow: str) -> dict | None:
        actor = Actor(token)
        with self.lock:
            with self.repo.connection() as database:
                row = self._owned(database, thread, workflow, actor)
                if State(row["status"]) not in BY_STATE:
                    raise BusinessError("INVALID_GATE", "The workflow has no pending approval.")
            existing = self.pending(token, thread, workflow)
            if existing:
                return existing
            self.graph.invoke(
                {"thread_id": thread, "workflow_id": workflow, "event": None},
                self._config(thread),
                context=actor,
            )
            return self.pending(token, thread, workflow)

    def resume(self, actor: Actor, event: GateEvent) -> dict:
        with self.lock:
            with self.repo.connection() as database:
                row = self._owned(database, event.thread_id, event.workflow_id, actor)
                existing = database.execute("SELECT 1 FROM events WHERE id=?", (event.event_id,))
                if existing.fetchone():
                    raise BusinessError("EVENT_REPLAY", "This decision was already submitted.")
                self._reviewer(event, actor)
                if (
                    row["version"] != event.proposal_version
                    or row["revision"] != event.revision
                    or row["status"] != GATE_STATES[event.gate]
                ):
                    raise BusinessError("STALE_GATE", "Reload the current approval before acting.")
                if event.action in ADVANCING_ACTIONS:
                    assurance(database, row, owner_digest(actor.token), self.actions.clock())
            pending = self.pending(actor.token, event.thread_id, event.workflow_id)
            expected = event.model_dump(exclude={"event_id", "action"})
            if pending != expected or event.action not in ACTIONS[event.gate]:
                raise BusinessError(
                    "INVALID_GATE", "The decision does not match the pending approval."
                )
            state = self.graph.invoke(
                Command(resume={event.interrupt_id: event.model_dump()}),
                self._config(event.thread_id),
                context=actor,
            )
            return {
                "workflow": state["result"],
                "gate": self.pending(actor.token, event.thread_id, event.workflow_id),
            }
