"""Numeric provider measurements scoped to the current application invocation."""

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar

_sink = ContextVar("provider_metrics", default=None)


@contextmanager
def provider_measurements(sink):
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def record_provider(provider, model, duration_ms, usage=None, *, failed=False, timed_out=False):
    sink = _sink.get()
    if sink is None:
        return
    total = usage.get("total_tokens") if isinstance(usage, Mapping) else None
    if type(total) is not int or not 0 <= total < 10**12:
        total = None
    try:
        if timed_out:
            sink(provider, model, duration_ms, total, failed, event="timeout")
        else:
            sink(provider, model, duration_ms, total, failed)
    except Exception:
        # Provider behavior must remain independent of measurements.
        pass


def record_retry(attempt):
    sink = _sink.get()
    if sink is not None:
        try:
            sink(None, None, None, None, False, event="retry", attempt=attempt)
        except Exception:
            pass
