"""Transactional, summary-only memory and cross-process conversation ownership."""

import json
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from insurance_poc.exceptions import ApplicationError, OwnershipError
from insurance_poc.rag.requirements import SearchRequirements

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_profiles (
    memory_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    memory_generation INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS conversation_sessions (
    session_id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL REFERENCES memory_profiles(memory_id) ON DELETE CASCADE,
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ended_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('active','ended','interrupted'))
);
CREATE TABLE IF NOT EXISTS conversation_summaries (
    summary_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL UNIQUE REFERENCES conversation_sessions(session_id) ON DELETE CASCADE,
    summary_text TEXT NOT NULL,
    structured_summary_json TEXT NOT NULL,
    summary_version INTEGER NOT NULL,
    last_summarized_turn INTEGER NOT NULL,
    dataset_fingerprint TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS session_profile ON conversation_sessions(memory_id);
CREATE INDEX IF NOT EXISTS summary_updated ON conversation_summaries(updated_at);
"""


class Summary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    preferences: SearchRequirements | None = None
    policy_ids: tuple[str, ...] = Field(default=(), max_length=60)
    unresolved: tuple[Literal["insufficient_policy_evidence"], ...] = ()
    outcome: Literal["discussion", "matches", "no_match"] = "discussion"

    @classmethod
    def parse(cls, raw: str):
        result = cls.model_validate_json(raw)
        if any(not re.fullmatch(r"[A-Z]{3}-[A-Z]{4}-\d{3}", key) for key in result.policy_ids):
            raise ValueError("The summary contains an invalid policy identifier.")
        return result

    def display(self) -> str:
        if self.preferences:
            return f"Previous insurance preferences: {self.preferences.semantic_query()}."
        return "A previous insurance discussion was saved."


@dataclass(frozen=True)
class Ticket:
    session_id: str
    generation: int


@dataclass(frozen=True)
class Checkpoint:
    summary: Summary
    turn: int
    version: int
    fingerprint: str


class MemoryRepository(Protocol):
    def start(self) -> Ticket: ...
    def save(self, ticket: Ticket, checkpoint: Checkpoint) -> bool: ...
    def latest(self, excluding: str) -> Checkpoint | None: ...
    def end(self, ticket: Ticket) -> None: ...
    def clear(self) -> None: ...
    def close(self) -> None: ...


class SQLiteMemory:
    """Tracks save sequence and deletion generation within each write transaction."""

    def __init__(self, path: Path | str, retained: int = 100):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            path, timeout=3, isolation_level=None, check_same_thread=False
        )
        self.lock = RLock()
        self.retained = retained
        try:
            self.connection.execute("PRAGMA foreign_keys = ON")
            version = self.connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in {0, 1}:
                raise ApplicationError("The memory database schema version is unsupported.")
            self.connection.executescript(
                f"BEGIN IMMEDIATE; {SCHEMA} PRAGMA user_version = 1; COMMIT;"
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO memory_profiles(memory_id) VALUES ('default')"
            )
        except BaseException:
            self.connection.close()
            raise

    @contextmanager
    def _write(self):
        with self.lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                yield self.connection
                self.connection.commit()
            except BaseException:
                self.connection.rollback()
                raise

    def start(self) -> Ticket:
        session_id = uuid4().hex
        with self._write() as db:
            generation = db.execute(
                "SELECT memory_generation FROM memory_profiles WHERE memory_id = 'default'",
            ).fetchone()[0]
            db.execute(
                "UPDATE conversation_sessions SET status='interrupted', ended_at=CURRENT_TIMESTAMP "
                "WHERE memory_id='default' AND status='active'",
            )
            db.execute(
                "INSERT INTO conversation_sessions(session_id, memory_id, status) "
                "VALUES (?, 'default', 'active')",
                (session_id,),
            )
            self._prune(db)
        return Ticket(session_id, generation)

    def _prune(self, db) -> None:
        db.execute(
            "DELETE FROM conversation_sessions WHERE session_id IN "
            "(SELECT session_id FROM conversation_sessions WHERE status <> 'active' "
            "ORDER BY started_at DESC, rowid DESC LIMIT -1 OFFSET ?)",
            (self.retained,),
        )

    def save(self, ticket: Ticket, checkpoint: Checkpoint) -> bool:
        raw = checkpoint.summary.model_dump_json()
        summary = Summary.parse(raw)
        if not re.fullmatch(r"[a-f0-9]{64}", checkpoint.fingerprint):
            raise ValueError("Invalid summary provenance fingerprint.")
        with self._write() as db:
            current = db.execute(
                "SELECT p.memory_generation, s.status, COALESCE(c.summary_version, 0), "
                "COALESCE(c.last_summarized_turn, 0) FROM conversation_sessions s "
                "JOIN memory_profiles p ON p.memory_id=s.memory_id "
                "LEFT JOIN conversation_summaries c ON c.session_id=s.session_id "
                "WHERE s.session_id=?",
                (ticket.session_id,),
            ).fetchone()
            if current is None:
                return False
            generation, status, version, turn = current
            if (
                generation != ticket.generation
                or status != "active"
                or checkpoint.version != version + 1
                or checkpoint.turn <= turn
            ):
                return False
            db.execute(
                "INSERT INTO conversation_summaries"
                "(summary_id,session_id,summary_text,structured_summary_json,summary_version,"
                "last_summarized_turn,dataset_fingerprint) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET summary_text=excluded.summary_text,"
                "structured_summary_json=excluded.structured_summary_json,"
                "summary_version=excluded.summary_version,"
                "last_summarized_turn=excluded.last_summarized_turn,"
                "dataset_fingerprint=excluded.dataset_fingerprint,updated_at=CURRENT_TIMESTAMP",
                (
                    uuid4().hex,
                    ticket.session_id,
                    summary.display(),
                    raw,
                    checkpoint.version,
                    checkpoint.turn,
                    checkpoint.fingerprint,
                ),
            )
            return True

    def latest(self, excluding: str) -> Checkpoint | None:
        with self.lock:
            rows = self.connection.execute(
                "SELECT structured_summary_json,last_summarized_turn,summary_version,"
                "dataset_fingerprint FROM conversation_summaries WHERE session_id<>? "
                "ORDER BY updated_at DESC, rowid DESC",
                (excluding,),
            ).fetchall()
        for raw, turn, version, fingerprint in rows:
            try:
                return Checkpoint(Summary.parse(raw), turn, version, fingerprint)
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
        return None

    def end(self, ticket: Ticket) -> None:
        with self._write() as db:
            db.execute(
                "UPDATE conversation_sessions SET ended_at=CURRENT_TIMESTAMP,status='ended' "
                "WHERE session_id=? AND status='active'",
                (ticket.session_id,),
            )
            self._prune(db)

    def clear(self) -> None:
        with self._write() as db:
            db.execute(
                "UPDATE memory_profiles SET memory_generation=memory_generation+1,"
                "updated_at=CURRENT_TIMESTAMP WHERE memory_id='default'",
            )
            db.execute("DELETE FROM conversation_sessions WHERE memory_id='default'")

    def close(self) -> None:
        with self.lock:
            self.connection.close()


class InMemoryRepository(SQLiteMemory):
    def __init__(self, retained: int = 100):
        super().__init__(":memory:", retained)


class ProfileLock:
    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def acquire(self) -> None:
        if self.handle is not None:
            raise OwnershipError("The local insurance profile is already in use.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise OwnershipError("The local insurance profile is already in use.") from None
        self.handle = handle

    def release(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None
