"""Owner-scoped chat and summaries in an independent SQLite store."""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import Field, JsonValue

from kavach.domain import Contract, Identifier
from kavach.repository import BusinessRepository, owner_digest, utc_now


class ChatTurn(Contract):
    event_id: Identifier
    label: str = Field(max_length=120)
    response: dict[str, JsonValue]
    request_digest: str | None = None


class MemorySummary(Contract):
    provenance: str = Field(max_length=128)
    content: dict[str, JsonValue]


class ChatRepository:
    def __init__(
        self,
        path: Path,
        business: BusinessRepository,
        clock: Callable[[], datetime] = utc_now,
        *,
        limit: int = 80,
    ):
        if limit < 1:
            raise ValueError("Chat retention limit must be positive.")
        self.path = path
        self.business = business
        self.clock = clock
        self.limit = limit
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as database, database:
            database.execute("PRAGMA journal_mode=WAL")
            version = database.execute("PRAGMA user_version").fetchone()[0]
            if version not in {0, 1}:
                raise ValueError("Unsupported chat database version.")
            database.executescript(
                """BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS chat_turns (
                    owner TEXT NOT NULL, thread TEXT NOT NULL, event TEXT NOT NULL,
                    data TEXT NOT NULL CHECK(json_valid(data)), created_at TEXT NOT NULL,
                    UNIQUE(owner,thread,event));
                CREATE TABLE IF NOT EXISTS summaries (
                    owner TEXT NOT NULL, thread TEXT NOT NULL, scope TEXT NOT NULL,
                    data TEXT NOT NULL CHECK(json_valid(data)), expires_at TEXT NOT NULL,
                    PRIMARY KEY(owner,thread,scope));
                PRAGMA user_version=1; COMMIT;"""
            )

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def _scope(self, token, thread):
        owner = owner_digest(token)
        with self.business.connection() as database:
            self.business.require_thread(database, thread, owner)
        return owner, thread

    def record(self, token, thread, turn: ChatTurn) -> None:
        owner, thread = self._scope(token, thread)
        with closing(self._connect()) as database, database:
            database.execute(
                "INSERT OR IGNORE INTO chat_turns VALUES (?,?,?,?,?)",
                (owner, thread, turn.event_id, turn.model_dump_json(), self.clock().isoformat()),
            )
            database.execute(
                "DELETE FROM chat_turns WHERE rowid IN (SELECT rowid FROM chat_turns "
                "WHERE owner=? AND thread=? ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                (owner, thread, self.limit),
            )

    def find(self, token, thread, event) -> ChatTurn | None:
        scope = self._scope(token, thread)
        with closing(self._connect()) as database:
            record = database.execute(
                "SELECT data FROM chat_turns WHERE owner=? AND thread=? AND event=?",
                (*scope, event),
            ).fetchone()
        return ChatTurn.model_validate_json(record[0]) if record else None

    def history(self, token, thread) -> list[ChatTurn]:
        scope = self._scope(token, thread)
        with closing(self._connect()) as database:
            records = database.execute(
                "SELECT data FROM chat_turns WHERE owner=? AND thread=? ORDER BY rowid", scope
            ).fetchall()
        return [ChatTurn.model_validate_json(record[0]) for record in records]

    def summarize(self, token, thread, scope, summary: MemorySummary) -> None:
        owner, thread = self._scope(token, thread)
        expires = self.clock() + timedelta(days=7)
        with closing(self._connect()) as database, database:
            database.execute(
                "INSERT INTO summaries VALUES (?,?,?,?,?) ON CONFLICT(owner,thread,scope) "
                "DO UPDATE SET data=excluded.data,expires_at=excluded.expires_at",
                (owner, thread, scope, summary.model_dump_json(), expires.isoformat()),
            )

    def summary(self, token, thread, scope, provenance) -> MemorySummary | None:
        owner, thread = self._scope(token, thread)
        with closing(self._connect()) as database:
            found = database.execute(
                "SELECT data FROM summaries WHERE owner=? AND thread=? AND scope=? AND expires_at>?",
                (owner, thread, scope, self.clock().isoformat()),
            ).fetchone()
        summary = MemorySummary.model_validate_json(found[0]) if found else None
        return summary if summary and summary.provenance == provenance else None

    def reset(self, token, thread) -> None:
        scope = self._scope(token, thread)
        with closing(self._connect()) as database, database:
            database.execute("DELETE FROM chat_turns WHERE owner=? AND thread=?", scope)
            database.execute("DELETE FROM summaries WHERE owner=? AND thread=?", scope)

    def threads(self, token) -> list[str]:
        with self.business.connection() as database:
            return [
                row["id"]
                for row in database.execute(
                    "SELECT id FROM threads WHERE owner_id=? ORDER BY rowid DESC",
                    (owner_digest(token),),
                )
            ]
