"""Transactional business persistence, independent of graph checkpoints and chat."""

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_hex

from kavach.domain import TERMINAL, BusinessError, State
from kavach.transitions import require_transition

SCHEMA = """
CREATE TABLE IF NOT EXISTS owners (
    id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL REFERENCES owners(id)
);
CREATE TABLE IF NOT EXISTS customers (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL REFERENCES owners(id),
    profile TEXT NOT NULL CHECK (json_valid(profile)),
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision > 0)
);
CREATE TABLE IF NOT EXISTS products (
    id TEXT NOT NULL,
    version TEXT NOT NULL,
    data TEXT NOT NULL CHECK (json_valid(data)),
    PRIMARY KEY (id, version)
);
CREATE TABLE IF NOT EXISTS workflows (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES threads(id),
    status TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision > 0),
    version INTEGER NOT NULL DEFAULT 0 CHECK (version >= 0),
    selection_id TEXT NOT NULL,
    selection_version TEXT NOT NULL,
    customer_id TEXT REFERENCES customers(id),
    expires_at TEXT,
    FOREIGN KEY (selection_id, selection_version) REFERENCES products(id, version)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_workflow
    ON workflows(thread_id) WHERE status NOT IN ('ISSUED', 'CANCELLED', 'EXPIRED', 'REVERSED');
CREATE TABLE IF NOT EXISTS quotes (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    customer_id TEXT NOT NULL REFERENCES customers(id),
    customer_revision INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    breakdown TEXT NOT NULL CHECK (json_valid(breakdown))
);
CREATE TABLE IF NOT EXISTS proposal_versions (
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    version INTEGER NOT NULL CHECK (version > 0),
    quote_id TEXT NOT NULL REFERENCES quotes(id),
    data TEXT NOT NULL CHECK (json_valid(data)),
    PRIMARY KEY (workflow_id, version)
);
CREATE TRIGGER IF NOT EXISTS frozen_proposal_update BEFORE UPDATE ON proposal_versions
    BEGIN SELECT RAISE(ABORT, 'proposal version is immutable'); END;
CREATE TRIGGER IF NOT EXISTS frozen_proposal_delete BEFORE DELETE ON proposal_versions
    BEGIN SELECT RAISE(ABORT, 'proposal version is immutable'); END;
CREATE TABLE IF NOT EXISTS underwriting (
    workflow_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    decision TEXT NOT NULL CHECK (json_valid(decision)),
    PRIMARY KEY (workflow_id, version),
    FOREIGN KEY (workflow_id, version) REFERENCES proposal_versions(workflow_id, version)
);
CREATE TABLE IF NOT EXISTS approvals (
    workflow_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    gate TEXT NOT NULL CHECK (gate IN ('REVIEW', 'G01', 'G02', 'G03')),
    interrupt_id TEXT NOT NULL UNIQUE,
    actor_id TEXT NOT NULL,
    event_id TEXT NOT NULL UNIQUE,
    action TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (workflow_id, version, gate),
    FOREIGN KEY (workflow_id, version) REFERENCES proposal_versions(workflow_id, version)
);
CREATE TABLE IF NOT EXISTS payments (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    attempt INTEGER NOT NULL CHECK (attempt BETWEEN 1 AND 3),
    event_id TEXT NOT NULL UNIQUE,
    amount_paise INTEGER NOT NULL CHECK (amount_paise > 0),
    currency TEXT NOT NULL CHECK (currency = 'INR'),
    mode TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('STARTED', 'UNKNOWN', 'FAILED', 'SUCCESS', 'REVERSED')),
    receipt TEXT UNIQUE,
    provider_outcome TEXT CHECK (provider_outcome IN ('SUCCESS', 'FAILED')),
    UNIQUE (workflow_id, attempt),
    FOREIGN KEY (workflow_id, version) REFERENCES proposal_versions(workflow_id, version)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_success
    ON payments(workflow_id) WHERE status = 'SUCCESS';
CREATE TABLE IF NOT EXISTS policies (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL UNIQUE REFERENCES workflows(id),
    payment_id TEXT NOT NULL UNIQUE REFERENCES payments(id),
    snapshot TEXT NOT NULL CHECK (json_valid(snapshot))
);
CREATE TRIGGER IF NOT EXISTS frozen_policy_update BEFORE UPDATE ON policies
    BEGIN SELECT RAISE(ABORT, 'policy is immutable'); END;
CREATE TRIGGER IF NOT EXISTS frozen_policy_delete BEFORE DELETE ON policies
    BEGIN SELECT RAISE(ABORT, 'policy is immutable'); END;
CREATE TABLE IF NOT EXISTS certificates (
    policy_id TEXT PRIMARY KEY REFERENCES policies(id),
    sha256 TEXT NOT NULL,
    published_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES threads(id),
    workflow_id TEXT REFERENCES workflows(id),
    kind TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    result TEXT NOT NULL CHECK (json_valid(result)),
    created_at TEXT NOT NULL
);
"""


def utc_now() -> datetime:
    return datetime.now(UTC)


def unique_id() -> str:
    return token_hex(16)


def owner_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class BusinessRepository:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as database:
            database.execute("PRAGMA journal_mode=WAL")
            version = database.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                database.executescript(f"BEGIN IMMEDIATE; {SCHEMA} PRAGMA user_version=1; COMMIT;")
            elif version != 1:
                raise BusinessError("SCHEMA_VERSION", "Unsupported business database version.")

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        database = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        try:
            database.row_factory = sqlite3.Row
            database.execute("PRAGMA foreign_keys=ON")
            database.execute("PRAGMA busy_timeout=5000")
            yield database
        finally:
            database.close()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        with self.connection() as database:
            database.execute("BEGIN IMMEDIATE")
            try:
                yield database
                database.commit()
            except BaseException:
                database.rollback()
                raise

    def create_thread(self, token: str | None = None) -> tuple[str, str]:
        if token is None:
            token = token_hex(32)
        owner = owner_digest(token)
        thread = unique_id()
        with self.write() as database:
            database.execute("INSERT OR IGNORE INTO owners VALUES (?)", (owner,))
            database.execute("INSERT INTO threads VALUES (?, ?)", (thread, owner))
        return thread, token

    @staticmethod
    def require_thread(database: sqlite3.Connection, thread: str, owner: str) -> None:
        row = database.execute(
            "SELECT 1 FROM threads WHERE id=? AND owner_id=?", (thread, owner)
        ).fetchone()
        if row is None:
            raise BusinessError("OWNERSHIP", "The conversation is unavailable.")

    @staticmethod
    def owned_workflow(database: sqlite3.Connection, workflow: str, owner: str) -> sqlite3.Row:
        row = database.execute(
            "SELECT w.* FROM workflows w JOIN threads t ON t.id=w.thread_id "
            "WHERE w.id=? AND t.owner_id=?",
            (workflow, owner),
        ).fetchone()
        if row is None:
            raise BusinessError("OWNERSHIP", "The workflow is unavailable.")
        return row

    @staticmethod
    def change_state(
        database: sqlite3.Connection, workflow: sqlite3.Row, expected: State, target: State
    ) -> None:
        if expected in TERMINAL:
            raise BusinessError("TERMINAL", "The workflow is complete.")
        require_transition(expected, target)
        changed = database.execute(
            "UPDATE workflows SET status=?, revision=revision+1 WHERE id=? "
            "AND status=? AND revision=?",
            (target, workflow["id"], expected, workflow["revision"]),
        ).rowcount
        if changed != 1:
            raise BusinessError("STALE_STATE", "Reload the current workflow before acting.")
