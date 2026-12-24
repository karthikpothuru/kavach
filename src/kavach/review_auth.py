"""Process-wide authentication for the shared training reviewer principal."""

from dataclasses import dataclass
from hashlib import sha256
import os
from secrets import compare_digest, token_hex
from threading import Lock
from time import monotonic

from kavach.domain import BusinessError

PRINCIPAL = "synthetic-reviewer"


@dataclass
class Session:
    generation: bytes
    created: float
    last_seen: float


class ReviewerAuth:
    def __init__(self, *, read_key=None, clock=monotonic, idle=900, lifetime=28_800):
        self.read_key = read_key or (lambda: os.getenv("KAVACH_REVIEWER_KEY"))
        self.clock = clock
        self.idle = idle
        self.lifetime = lifetime
        self.sessions = {}
        self.failures = 0
        self.failure_window = 0.0
        self.lock = Lock()

    @staticmethod
    def _digest(value):
        return sha256(value.encode()).digest()

    def _generation(self):
        key = self.read_key()
        return self._digest(key) if key and key.strip() else None

    def _valid(self, record, now, generation):
        return (
            generation is not None
            and compare_digest(record.generation, generation)
            and now - record.last_seen < self.idle
            and now - record.created < self.lifetime
        )

    def login(self, credential: str) -> str:
        with self.lock:
            now = self.clock()
            if now >= self.failure_window:
                self.failures = 0
                self.failure_window = now + 30
            generation = self._generation()
            if (
                self.failures >= 5
                or generation is None
                or not isinstance(credential, str)
                or len(credential) > 4096
                or not compare_digest(self._digest(credential), generation)
            ):
                self.failures += 1
                raise BusinessError("REVIEW_AUTH", "Sign-in failed. Try again in a moment.")
            self.sessions = {
                session: record
                for session, record in self.sessions.items()
                if self._valid(record, now, generation)
            }
            if len(self.sessions) >= 128:
                raise BusinessError("REVIEW_AUTH", "Sign-in failed. Try again in a moment.")
            self.failures = 0
            session = token_hex(32)
            self.sessions[self._digest(session)] = Session(generation, now, now)
            return session

    def require(self, session: str | None) -> str:
        with self.lock:
            now = self.clock()
            key = self._digest(session) if isinstance(session, str) and len(session) == 64 else None
            record = self.sessions.get(key)
            if record and self._valid(record, now, self._generation()):
                record.last_seen = now
                return PRINCIPAL
            self.sessions.pop(key, None)
            raise BusinessError("REVIEW_AUTH", "Sign in to the underwriting portal.")

    def logout(self, session: str | None) -> None:
        if isinstance(session, str) and len(session) == 64:
            with self.lock:
                self.sessions.pop(self._digest(session), None)
