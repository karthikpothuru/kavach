import sqlite3
from contextlib import closing

import pytest

from kavach.controller import Controller
from kavach.issuance import Issuance
from kavach.repository import BusinessRepository
from kavach.review_store import ReviewStore
from test_issuance import settled
from test_purchase import stamp
from test_v31_onboarding import register
from test_v31_selection import prepare_approval


def copy_legacy(source, destination):
    with closing(sqlite3.connect(source)) as db, closing(sqlite3.connect(destination)) as copy:
        db.backup(copy)
        copy.executescript("""
            DROP TRIGGER project_referral;
            DROP TABLE review_intents;
            DROP TABLE review_responses;
            DROP TABLE review_decisions;
            DROP TABLE review_requests;
            PRAGMA user_version=5;
        """)


def test_additive_legacy_referral_and_issued_migration(tmp_path):
    app = Controller(tmp_path / "old")
    thread, token = app.new_chat()
    register(app, token, thread)
    gate = prepare_approval(app, token, thread, requires_review=True)
    assert gate["gate"] == "REVIEW"
    app.close()
    target = tmp_path / "legacy.db"
    copy_legacy(app.repository.path, target)
    identifiers = []
    for _ in range(2):
        repository = BusinessRepository(target)
        with repository.connection() as db:
            row = ReviewStore(repository).current(db, thread)
            assert row["status"] == "pending" and row["workflow_id"] == gate["workflow_id"]
            identifiers.append(row["id"])
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    assert len(set(identifiers)) == 1

    actions, issue_thread, issue_token, payment = settled(tmp_path / "paid")
    service = Issuance(actions, tmp_path / "certificates")
    issued = service.issue(issue_token, stamp(issue_thread, payment, "migrate-issue"))
    service.publish(issue_token, issue_thread, issued["policy_id"])
    with actions.repository.connection() as db:
        expected = db.execute("SELECT snapshot FROM policies").fetchone()[0]
    target = tmp_path / "legacy-issued.db"
    copy_legacy(actions.repository.path, target)
    with BusinessRepository(target).connection() as db:
        assert db.execute("SELECT snapshot FROM policies").fetchone()[0] == expected
        assert db.execute("SELECT count(*) FROM review_requests").fetchone()[0] == 0
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_decision_events_are_single_and_immutable(tmp_path):
    app = Controller(tmp_path)
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        gate = prepare_approval(app, token, thread, requires_review=True)
        with app.repository.write() as db:
            row = ReviewStore(app.repository).current(db, thread)
            command = (
                "event",
                row["id"],
                "approve",
                "",
                "synthetic-reviewer",
                gate["interrupt_id"],
                gate["opened_at"],
                gate["opened_at"],
            )
            db.execute("INSERT INTO review_decisions VALUES (?,?,?,?,?,?,?,?)", command)
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(
                    "INSERT INTO review_decisions VALUES (?,?,?,?,?,?,?,?)",
                    ("another", *command[1:]),
                )
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute("DELETE FROM review_decisions")
    finally:
        app.close()
