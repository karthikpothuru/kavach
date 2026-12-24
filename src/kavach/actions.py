"""Typed event context and atomic deduplication for business commands."""

import hashlib
import json
import sqlite3
from collections.abc import Callable
from datetime import datetime

from kavach.domain import BusinessError, Contract, Identifier
from kavach.repository import BusinessRepository, owner_digest, utc_now


class CommandInput(Contract):
    id: Identifier
    thread_id: Identifier
    workflow_id: Identifier | None = None
    revision: int | None = None
    proposal_version: int | None = None


class BusinessActions:
    def __init__(self, repository: BusinessRepository, clock: Callable[[], datetime] = utc_now):
        self.repository = repository
        self.clock = clock

    def execute(
        self,
        token: str,
        event: CommandInput,
        kind: str,
        payload: Contract | None,
        apply: Callable[[sqlite3.Connection, str], dict],
    ) -> dict:
        return self._execute_owned(owner_digest(token), event, kind, payload, apply)

    def _execute_owned(self, owner, event, kind, payload, apply):
        material = [kind, event.model_dump(mode="json")]
        material.append(payload.model_dump(mode="json") if payload is not None else None)
        digest = hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        with self.repository.write() as database:
            self.repository.require_thread(database, event.thread_id, owner)
            existing = database.execute(
                "SELECT thread_id,request_hash,result FROM events WHERE id=?", (event.id,)
            ).fetchone()
            if existing:
                if existing["thread_id"] != event.thread_id or existing["request_hash"] != digest:
                    raise BusinessError(
                        "EVENT_REPLAY", "This event identifier has already been used."
                    )
                return json.loads(existing["result"])
            result = apply(database, owner)
            database.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    event.id,
                    event.thread_id,
                    result.get("workflow_id", event.workflow_id),
                    kind,
                    digest,
                    json.dumps(result),
                    self.clock().isoformat(),
                ),
            )
            return result

    def workflow(self, database, event: CommandInput, owner: str, *, stamped: bool = True):
        if event.workflow_id is None:
            raise BusinessError("WORKFLOW_REQUIRED", "Select a workflow first.")
        row = self.repository.owned_workflow(database, event.workflow_id, owner)
        if row["thread_id"] != event.thread_id:
            raise BusinessError("OWNERSHIP", "The workflow is unavailable.")
        if stamped and event.revision != row["revision"]:
            raise BusinessError("STALE_STATE", "Reload the current workflow before acting.")
        if event.proposal_version is not None and event.proposal_version != row["version"]:
            raise BusinessError("STALE_VERSION", "This proposal version is no longer current.")
        return row

    def current(self, token: str, thread_id: str) -> dict | None:
        with self.repository.connection() as database:
            self.repository.require_thread(database, thread_id, owner_digest(token))
            row = database.execute(
                "SELECT * FROM workflows WHERE thread_id=? ORDER BY rowid DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
            return workflow_result(row) if row else None


def workflow_result(row) -> dict:
    return {
        "workflow_id": row["id"],
        "status": row["status"],
        "revision": row["revision"],
        "proposal_version": row["version"],
        "customer_id": row["customer_id"],
        "product_id": row["selection_id"],
        "product_version": row["selection_version"],
        "expires_at": row["expires_at"],
    }
