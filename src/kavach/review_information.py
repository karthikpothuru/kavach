"""Owner-submitted supplemental context and deterministic reassessment."""

from datetime import datetime
from hashlib import sha256

from pydantic import Field, field_validator

from kavach.actions import CommandInput, workflow_result
from kavach.domain import BusinessError, Contract, Identifier, State
from kavach.proposal import CategoryProposalSnapshot, current_quote, proposal_snapshot
from kavach.reviewer import safe_review_text
from kavach.review_store import ReviewStore


class Information(Contract):
    review_id: Identifier
    version: int = Field(ge=1)
    round: int = Field(ge=1)
    response: str = Field(min_length=1, max_length=1000, repr=False)

    @field_validator("response")
    @classmethod
    def _normalize(cls, value):
        value = safe_review_text(value)
        if not value:
            raise ValueError("Enter the requested information.")
        return value


def respond(actions, underwriting, approvals, token, command, information):
    store = ReviewStore(actions.repository)

    def append(database, owner):
        row = actions.workflow(database, command, owner)
        review = store.current(database, command.thread_id)
        if (
            review is None
            or review["id"] != information.review_id
            or review["round"] != information.round
            or review["version"] != information.version
            or review["status"] != "request_info"
            or review["apply_status"] != "APPLIED"
            or row["status"] != State.REVIEW_INFO_PENDING
        ):
            raise BusinessError("REVIEW_STALE", "This information request is no longer current.")
        now = actions.clock()
        if datetime.fromisoformat(row["expires_at"]) <= now:
            raise BusinessError("PROPOSAL_EXPIRED", "The proposal is expired. Start a new quote.")
        proposal, quote = proposal_snapshot(database, row)
        current_quote(database, row, quote["id"], owner, now,
                      allow_illustration=isinstance(proposal, CategoryProposalSnapshot))
        database.execute(
            "INSERT INTO review_responses VALUES (?,?,?,?)",
            (review["id"], command.id, information.response, now.isoformat()),
        )
        database.execute(
            "INSERT INTO proposal_versions SELECT workflow_id, version+1, quote_id, data FROM proposal_versions "
            "WHERE workflow_id=? AND version=?",
            (row["id"], row["version"]),
        )
        actions.repository.change_state(
            database, row, State.REVIEW_INFO_PENDING, State.PROPOSAL_DRAFT
        )
        database.execute("UPDATE workflows SET version=version+1 WHERE id=?", (row["id"],))
        return workflow_result(
            actions.workflow(
                database,
                command.model_copy(update={"proposal_version": None}),
                owner,
                stamped=False,
            )
        )

    draft = actions.execute(token, command, "review_response", information, append)
    reassessment = CommandInput(
        id=sha256(f"reassess:{command.id}".encode()).hexdigest(),
        thread_id=command.thread_id,
        workflow_id=draft["workflow_id"],
        revision=draft["revision"],
        proposal_version=draft["proposal_version"],
    )
    result = underwriting.submit(token, reassessment)
    latest = actions.current(token, command.thread_id)
    if (
        latest
        and latest["workflow_id"] == result["workflow_id"]
        and latest["revision"] == result["revision"]
        and result["status"] in {State.REVIEW_PENDING, State.PROPOSAL_APPROVAL_PENDING}
    ):
        result["gate"] = approvals.start(token, command.thread_id, result["workflow_id"])
    return result
