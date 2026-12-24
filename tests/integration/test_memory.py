import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.evaluation import PRIVATE, PROFILE
from insurance_poc.exceptions import ApplicationError, OwnershipError, ProviderError
from insurance_poc.memory import Checkpoint, ProfileLock, SQLiteMemory, Summary

SEARCH = "Find a 40-year pure term policy with minimum 1 crore coverage"
FINGERPRINT = "a" * 64


def test_sqlite_atomic_rollback_prior_summary_and_stale_write(tmp_path):
    path = tmp_path / "memory.db"
    memory = SQLiteMemory(path, retained=2)
    ticket = memory.start()
    cp = Checkpoint(Summary(outcome="matches"), 5, 1, FINGERPRINT)
    assert memory.save(ticket, cp)
    assert memory.latest("") == cp
    assert not memory.save(ticket, cp)
    assert not memory.save(ticket, Checkpoint(Summary(), 9, 3, FINGERPRINT))
    memory.connection.execute(
        "CREATE TRIGGER fail_summary BEFORE UPDATE ON conversation_summaries "
        "BEGIN SELECT RAISE(ABORT,'failure'); END",
    )
    with pytest.raises(sqlite3.IntegrityError):
        memory.save(ticket, Checkpoint(Summary(outcome="no_match"), 6, 2, FINGERPRINT))
    assert memory.latest("") == cp
    memory.clear()
    assert memory.latest("") is None
    assert not memory.save(ticket, Checkpoint(Summary(), 7, 2, FINGERPRINT))
    replacement = memory.start()
    assert replacement.generation > ticket.generation
    memory.end(replacement)
    memory.close()


def test_sqlite_schema_retention_interruption_validation(tmp_path):
    path = tmp_path / "memory.db"
    first = SQLiteMemory(path, retained=2)
    old = first.start()
    assert first.save(old, Checkpoint(Summary(), 1, 1, FINGERPRINT))
    first.close()
    second = SQLiteMemory(path, retained=2)
    recovered = second.start()
    assert second.latest(recovered.session_id).turn == 1
    assert (
        second.connection.execute(
            "SELECT status FROM conversation_sessions WHERE session_id=?",
            (old.session_id,),
        ).fetchone()[0]
        == "interrupted"
    )
    with pytest.raises(ValueError):
        second.save(recovered, Checkpoint(Summary(policy_ids=("Mira",)), 1, 1, FINGERPRINT))
    with pytest.raises(ValueError, match="fingerprint"):
        second.save(recovered, Checkpoint(Summary(), 1, 1, "incorrect"))
    second.end(recovered)
    for _ in range(4):
        second.end(second.start())
    assert (
        second.connection.execute("SELECT COUNT(*) FROM conversation_sessions").fetchone()[0] == 2
    )
    second.connection.execute("PRAGMA user_version=99")
    second.close()
    with pytest.raises(ApplicationError, match="schema"):
        SQLiteMemory(path)


def test_cross_process_lock_is_released_after_process_exit(tmp_path):
    path = tmp_path / "shared.lock"
    lease = ProfileLock(path)
    root = Path(__file__).resolve().parents[2] / "src"
    child_code = f"""
import sys
from pathlib import Path

sys.path.insert(0, {str(root)!r})
from insurance_poc.memory import ProfileLock
from insurance_poc.exceptions import OwnershipError

lock = ProfileLock(Path(sys.argv[1]))
try:
    lock.acquire()
except OwnershipError:
    sys.exit(11)
"""
    lease.acquire()
    assert (
        subprocess.run([sys.executable, "-c", child_code, str(path)], timeout=30).returncode == 11
    )
    lease.release()
    assert subprocess.run([sys.executable, "-c", child_code, str(path)], timeout=30).returncode == 0
    lease.acquire()
    lease.release()


def test_recovery_after_reopen_and_new_requirements_override(config, caplog):
    first = initialize_application(config, offline=True)
    sid = first.create_session()
    first.process_message(Message(session_id=sid, text=PROFILE))
    first.process_message(Message(session_id=sid, text=SEARCH))
    first.end_session(sid)
    first.close_application()
    second = initialize_application(config, offline=True)
    try:
        sid = second.create_session()

        def turn(text):
            return second.process_message(Message(session_id=sid, text=text))

        assert "Complete onboarding" in turn("resume").text
        turn(PROFILE)
        assert "term 40" in turn("resume").text
        turn("confirm resume")
        assert second.session.requirements.term == 40
        turn("Increase coverage to at least 2 crore")
        turn("resume")
        turn("confirm resume")
        assert second.session.requirements.min_coverage == 20_000_000
        ticket = second.session.ticket
        turn("clear memory")
        turn("confirm clear memory")
        assert second.memory.latest("") is None and second.session.profile.missing
        assert not second.memory.save(ticket, Checkpoint(Summary(), 10, 1, FINGERPRINT))
        contents = (
            "\n".join(second.memory.connection.iterdump()).casefold() + caplog.text.casefold()
        )
        assert not any(fragment in contents for fragment in PRIVATE)
    finally:
        second.close_application()


def test_removed_policy_reference_is_revalidated(app):
    old = app.memory.start()
    assert app.memory.save(
        old, Checkpoint(Summary(policy_ids=("ABC-TEST-999",)), 1, 1, FINGERPRINT)
    )
    app.memory.end(old)
    sid = app.create_session()
    app.process_message(Message(session_id=sid, text=PROFILE))
    app.process_message(Message(session_id=sid, text="resume"))
    reply = app.process_message(Message(session_id=sid, text="confirm resume"))
    assert "unavailable" in reply.text
    assert app.session.shown == ()


def test_summary_failure_preserves_checkpoint_and_warns(app, onboard, monkeypatch):
    for _ in range(5):
        onboard(SEARCH)
    prior = app.session.checkpoint

    def failure(*_):
        raise ProviderError("synthetic test failure")

    monkeypatch.setattr(app.orchestrator, "summary", failure)
    for _ in range(7):
        reply = onboard(SEARCH)
    assert app.session.checkpoint == prior
    assert "could not be saved" in reply.text or len(app.session.pending) < 6
    assert app.memory.latest("") == prior
    assert "could not be saved" in onboard("exit").text


def test_configured_memory_disabled_and_logical_session_conflict(config):
    config.memory.long_term.enabled = False
    first = initialize_application(config, offline=True)
    second = initialize_application(config, offline=True)
    try:
        sid = first.create_session()
        with pytest.raises(OwnershipError):
            first.create_session()
        with pytest.raises(OwnershipError):
            second.create_session()
        assert not first.get_session_status(sid)["persistent_memory"]
        first.end_session(sid)
        assert second.create_session()
    finally:
        first.close_application()
        second.close_application()


def test_v350_live_summary_missing_preferences_is_never_saved(app, onboard, monkeypatch):
    """Reproduce the Ollama mismatch without accepting an incomplete model response."""
    onboard(SEARCH)
    assert app.session.requirements and app.session.requirements.term == 40
    previous = app.session.checkpoint
    original = app.orchestrator.model.structured

    def missing_preferences(task, payload, schema):
        value = original(task, payload, schema)
        if schema is Summary:
            assert payload["current"]["preferences"]["term"] == 40
            return value.model_copy(update={"preferences": None})
        return value

    monkeypatch.setattr(app.orchestrator.model, "structured", missing_preferences)
    with pytest.raises(ProviderError, match="validated session facts"):
        app.orchestrator.summary(app.session)
    assert not app._summarize(app.session)
    assert app.session.checkpoint == previous
    assert app.memory.latest("") == previous
