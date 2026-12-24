"""Local, non-authorizing correlation and a short read budget for telemetry."""

from contextlib import closing
import sqlite3

LINEAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS trace_thread_lineage (
    thread_id TEXT PRIMARY KEY REFERENCES threads(id) ON DELETE CASCADE,
    reference TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trace_workflow_lineage (
    workflow_id TEXT PRIMARY KEY REFERENCES workflows(id) ON DELETE CASCADE,
    reference TEXT NOT NULL
);
INSERT OR IGNORE INTO trace_thread_lineage
SELECT id, lower(hex(randomblob(16))) FROM threads;
INSERT OR IGNORE INTO trace_workflow_lineage
SELECT id, lower(hex(randomblob(16))) FROM workflows;
CREATE TRIGGER IF NOT EXISTS map_trace_thread AFTER INSERT ON threads
BEGIN
    INSERT INTO trace_thread_lineage VALUES (NEW.id, lower(hex(randomblob(16))));
END;
CREATE TRIGGER IF NOT EXISTS map_trace_workflow AFTER INSERT ON workflows
BEGIN
    INSERT INTO trace_workflow_lineage VALUES (NEW.id, lower(hex(randomblob(16))));
END;
"""


def lookup(path, thread, workflow):
    with closing(sqlite3.connect(path, uri=True, timeout=0)) as database:
        if workflow:
            record = database.execute(
                "SELECT x.reference FROM trace_workflow_lineage x "
                "JOIN workflows w ON w.id=x.workflow_id WHERE x.workflow_id=? AND w.thread_id=?",
                (workflow, thread),
            ).fetchone()
        else:
            record = database.execute(
                "SELECT reference FROM trace_thread_lineage WHERE thread_id=?", (thread,)
            ).fetchone()
        return record[0] if record else None
