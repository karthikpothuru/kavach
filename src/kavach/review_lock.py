"""Crash-release mutual exclusion for shared SQLite and LangGraph mutations."""

from contextlib import contextmanager
import os
from time import monotonic, sleep

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from kavach.domain import BusinessError


@contextmanager
def review_lock(runtime, timeout=5):
    with (runtime / "review-mutations.lock").open("a+b") as stream:
        deadline = monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if monotonic() >= deadline:
                    raise BusinessError(
                        "REVIEW_BUSY", "The proposal is busy. Try again shortly."
                    ) from None
                sleep(0.05)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
