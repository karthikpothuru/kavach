"""Optional request cap shared by the closure runner and browser process."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from insurance_poc.exceptions import ProviderError


class GeminiBudget:
    def __init__(self, path: Path, limit: int):
        if limit < 1:
            raise ValueError("Gemini request cap must be positive.")
        self.path = path
        self.limit = limit
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, "
                "request_limit INTEGER NOT NULL, used INTEGER NOT NULL)"
            )
            db.execute("INSERT OR IGNORE INTO budget VALUES (1, ?, 0)", (limit,))
            configured = db.execute("SELECT request_limit FROM budget WHERE id=1").fetchone()
            if configured != (limit,):
                raise ValueError("The Gemini ledger already has a different request cap.")

    @classmethod
    def configured(cls):
        path = os.getenv("INSURANCE_GEMINI_LEDGER")
        limit = os.getenv("INSURANCE_GEMINI_CALL_LIMIT")
        if path is None and limit is None:
            return None
        if not path or not limit:
            raise ValueError("Specify both Gemini budget environment settings.")
        return cls(Path(path), int(limit))

    def consume(self, request=None):
        with closing(sqlite3.connect(self.path)) as db, db:
            updated = db.execute("UPDATE budget SET used=used+1 WHERE id=1 AND used<request_limit")
            if updated.rowcount != 1:
                raise ProviderError("The authorized Gemini request cap has been reached.")

    def used(self) -> int:
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT used FROM budget WHERE id=1").fetchone()[0]
