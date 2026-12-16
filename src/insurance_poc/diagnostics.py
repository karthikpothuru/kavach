"""Local, correlated application events. Callers supply allowlisted metadata only."""

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4

LOG = logging.getLogger(__name__)
CORRELATION: ContextVar[str | None] = ContextVar("correlation", default=None)


@contextmanager
def trace_turn():
    token = CORRELATION.set(uuid4().hex)
    try:
        yield
    finally:
        CORRELATION.reset(token)


def event(name: str, **metadata):
    LOG.info(
        "execution_trace %s",
        json.dumps({"event": name, "correlation": CORRELATION.get(), **metadata}),
    )
