"""Validate additive migration using only generated synthetic records."""

import hashlib
import sqlite3
import shutil
from contextlib import closing
import pytest
from kavach.controller import Controller
from test_as7_servicing import issued


@pytest.mark.parametrize("line", ["A", "B"])
def test_distinct_schema_seven_and_rollback(tmp_path, line):
    root = tmp_path / "synthetic"
    app = Controller(root)
    try:
        thread, token, policy = issued(app)
        pdf = app.issuance.certificate(token, thread, policy)
    finally:
        app.close()

    def history(folder):
        with closing(sqlite3.connect(folder / "kavach_business.db")) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert not db.execute("PRAGMA foreign_key_check").fetchall()
            return [
                db.execute("SELECT * FROM " + t).fetchall()
                for t in ("policies", "payments", "certificates", "approvals")
            ]

    with closing(sqlite3.connect(root / "kavach_business.db")) as db:
        if line == "A":
            db.executescript("DROP TABLE lifecycle_capabilities;")
        else:
            db.executescript(
                "DROP TRIGGER map_trace_thread; DROP TRIGGER map_trace_workflow; DROP TABLE trace_thread_lineage; DROP TABLE trace_workflow_lineage;"
            )
        db.execute("PRAGMA user_version=7")
        db.commit()
    frozen = history(root)
    digest = hashlib.sha256((root / "kavach_business.db").read_bytes()).digest()
    target = shutil.copytree(root, tmp_path / "isolated")
    for _ in range(2):
        app = Controller(target)
        try:
            app.issuance.publish(token, thread, policy)
            assert app.issuance.certificate(token, thread, policy) == pdf
            with app.repository.read() as db:
                assert db.execute("PRAGMA user_version").fetchone()[0] == 8
                assert db.execute("SELECT COUNT(*) FROM lifecycle_capabilities").fetchone()[0] == 60
                assert db.execute("SELECT COUNT(*) FROM trace_thread_lineage").fetchone()[0]
        finally:
            app.close()
        assert history(target) == frozen
        with closing(sqlite3.connect(target / "kavach_checkpoints.db")) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    rollback = shutil.copytree(root, tmp_path / "rollback")
    assert hashlib.sha256((rollback / "kavach_business.db").read_bytes()).digest() == digest
    assert history(rollback) == frozen
