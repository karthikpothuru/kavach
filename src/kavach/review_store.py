"""Durable referral projection, append-only decisions and application intents."""

REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS review_requests (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    version INTEGER NOT NULL CHECK (version > 0),
    round INTEGER NOT NULL CHECK (round > 0),
    revision INTEGER NOT NULL,
    submitted_at TEXT NOT NULL,
    UNIQUE (workflow_id, version),
    UNIQUE (workflow_id, round),
    FOREIGN KEY (workflow_id, version) REFERENCES underwriting(workflow_id, version)
);
CREATE INDEX IF NOT EXISTS review_submission_order ON review_requests(submitted_at, id);
CREATE TABLE IF NOT EXISTS review_decisions (
    event_id TEXT PRIMARY KEY,
    review_id TEXT NOT NULL UNIQUE REFERENCES review_requests(id),
    action TEXT NOT NULL CHECK (action IN ('approve','reject','request_info')),
    remarks TEXT NOT NULL CHECK (length(remarks) <= 1000 AND (action='approve' OR length(trim(remarks))>0)),
    principal TEXT NOT NULL CHECK (principal='synthetic-reviewer'),
    interrupt_id TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    decided_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS immutable_review_decision_update BEFORE UPDATE ON review_decisions
    BEGIN SELECT RAISE(ABORT, 'review decision is immutable'); END;
CREATE TRIGGER IF NOT EXISTS immutable_review_decision_delete BEFORE DELETE ON review_decisions
    BEGIN SELECT RAISE(ABORT, 'review decision is immutable'); END;
CREATE TABLE IF NOT EXISTS review_intents (
    event_id TEXT PRIMARY KEY REFERENCES review_decisions(event_id),
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING','APPLIED','CONFLICT')),
    attempts INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_responses (
    review_id TEXT PRIMARY KEY REFERENCES review_requests(id),
    event_id TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL CHECK(length(trim(text)) BETWEEN 1 AND 1000),
    submitted_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS project_referral AFTER UPDATE OF status ON workflows
WHEN NEW.status='REVIEW_PENDING' AND OLD.status!='REVIEW_PENDING'
BEGIN
    INSERT INTO review_requests
    SELECT lower(hex(randomblob(16))), NEW.id, NEW.version,
           COALESCE(MAX(r.round),0)+1, NEW.revision, strftime('%Y-%m-%dT%H:%M:%fZ','now')
      FROM review_requests r WHERE r.workflow_id=NEW.id;
END;
INSERT OR IGNORE INTO review_requests
SELECT lower(hex(randomblob(16))), w.id, w.version, 1, w.revision,
       COALESCE((SELECT max(e.created_at) FROM events e WHERE e.workflow_id=w.id
                 AND e.kind='underwriting_submit'), strftime('%Y-%m-%dT%H:%M:%fZ','now'))
  FROM workflows w JOIN underwriting u ON u.workflow_id=w.id AND u.version=w.version
 WHERE w.status='REVIEW_PENDING' AND json_extract(u.decision,'$.outcome')='REFER_FOR_REVIEW';
"""

REVIEW_PROJECTION = """
SELECT r.*, w.thread_id, w.customer_id, w.selection_id AS product_id,
       t.owner_id, w.status AS workflow_status, w.version AS active_version,
       w.revision AS active_revision, d.action, d.event_id, d.remarks, d.principal,
       json_extract(q.breakdown,'$.request.coverage') AS coverage,
       json_extract(q.breakdown,'$.age') AS age,
       d.decided_at, d.interrupt_id, d.opened_at, i.status AS apply_status,
       CASE WHEN json_extract(p.data,'$.requires_review') THEN 'Manual referral'
            ELSE 'Coverage threshold' END AS reason,
       CASE WHEN i.status='CONFLICT' THEN 'conflict'
            WHEN i.status='PENDING' THEN 'applying'
            WHEN d.action IS NOT NULL THEN d.action
            WHEN a.action IS NOT NULL THEN a.action
            WHEN w.status='CANCELLED' THEN 'cancelled'
            WHEN w.status!='REVIEW_PENDING' OR w.version!=r.version OR w.revision!=r.revision
                 THEN 'superseded'
            ELSE 'pending' END AS status
  FROM review_requests r JOIN workflows w ON w.id=r.workflow_id
  JOIN threads t ON t.id=w.thread_id
  JOIN proposal_versions p ON p.workflow_id=r.workflow_id AND p.version=r.version
  JOIN quotes q ON q.id=p.quote_id
  LEFT JOIN review_decisions d ON d.review_id=r.id
  LEFT JOIN review_intents i ON i.event_id=d.event_id
  LEFT JOIN approvals a ON a.workflow_id=r.workflow_id AND a.version=r.version AND a.gate='REVIEW'
"""


class ReviewStore:
    def __init__(self, repository):
        self.repository = repository

    def get(self, database, review_id):
        return database.execute(REVIEW_PROJECTION + " WHERE r.id=?", (review_id,)).fetchone()

    def current(self, database, thread):
        return database.execute(
            REVIEW_PROJECTION + " WHERE w.thread_id=? AND w.id=(SELECT id FROM workflows "
            "WHERE thread_id=? ORDER BY rowid DESC LIMIT 1) ORDER BY r.round DESC LIMIT 1",
            (thread, thread),
        ).fetchone()
