"""Idempotent training policy issuance, PDF publication and read-only servicing."""

import hashlib
import json
import os
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from insurance_poc.guardrails import trusted_source_text
from kavach.actions import BusinessActions, CommandInput, workflow_result
from kavach.approvals import gate_read
from kavach.domain import BusinessError, Product, State
from kavach.proposal import Quote, proposal_snapshot
from kavach.purchase import PaymentMode
from kavach.repository import owner_digest, unique_id
from kavach.underwriting import Decision, Outcome

DISCLAIMER = (
    "TRAINING AND DEMONSTRATION ONLY — THIS DOCUMENT DOES NOT PROVIDE ACTUAL "
    "INSURANCE COVERAGE AND IS NOT A LEGALLY BINDING INSURANCE CONTRACT."
)
RECOVERY_LIMIT = 3


def expiry(start: date, term: int) -> date:
    try:
        return start.replace(year=start.year + term)
    except ValueError:
        return start.replace(year=start.year + term, day=28)


def render_certificate(path: Path, snapshot: dict) -> None:
    canvas = Canvas(str(path), pagesize=A4, invariant=1)
    canvas.setTitle("KAVACH synthetic policy certificate")
    canvas.setFont("Helvetica-Bold", 19)
    canvas.drawString(48, 785, "KAVACH · Training Certificate")
    canvas.setFont("Helvetica-Bold", 10)
    explanation = canvas.beginText(48, 755)
    text = DISCLAIMER.split("ACTUAL ")
    explanation.textLines(text[0] + "ACTUAL\n" + text[1])
    canvas.drawText(explanation)
    body = canvas.beginText(48, 706)
    body.setFont("Helvetica", 12)
    fields = (
        ("Policy reference", snapshot["policy_id"]),
        ("Catalog UIN", snapshot["product"]["uin"]),
        ("Synthetic insurer", snapshot["product"]["insurer"]),
        ("Stored coverage", f"INR {snapshot['product']['coverage']:,}"),
        ("Mock installment", f"INR {snapshot['quote']['installment']}"),
        ("Issue date", snapshot["issued"]),
        ("Start date", snapshot["start"]),
        ("End date", snapshot["end"]),
        ("Mock receipt", snapshot["receipt"]),
    )
    for label, value in fields:
        body.textLine(f"{label}: {value}")
        body.moveCursor(0, 9)
    canvas.drawText(body)
    canvas.save()


class Issuance:
    def __init__(
        self,
        actions: BusinessActions,
        certificate_dir: Path,
        *,
        wording: Callable[[Product], list[dict]] | None = None,
        render: Callable[[Path, dict], None] = render_certificate,
        fault: Callable[[str], None] | None = None,
    ):
        self.actions = actions
        self.repository = actions.repository
        self.certificate_dir = certificate_dir.resolve()
        self.wording = wording or (lambda _: [])
        self.render = render
        self.fault = fault

    def issue(self, token: str, event: CommandInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            if event.proposal_version != row["version"]:
                raise BusinessError("STALE_VERSION", "Use the current approved proposal.")
            existing = database.execute(
                "SELECT id FROM policies WHERE workflow_id=?", (row["id"],)
            ).fetchone()
            if existing:
                return {**workflow_result(row), "policy_id": existing["id"]}
            stage = State(row["status"])
            if stage not in {State.ISSUANCE_PENDING, State.ISSUANCE_RECOVERY_PENDING}:
                raise BusinessError("ISSUANCE_STATE", "Issuance requires a verified mock payment.")
            payment = database.execute(
                "SELECT * FROM payments WHERE workflow_id=? AND version=? AND status='SUCCESS' "
                "AND provider_outcome='SUCCESS' AND receipt IS NOT NULL",
                (row["id"], row["version"]),
            ).fetchone()
            if payment is None:
                raise BusinessError("PAYMENT_REQUIRED", "No verified mock payment was found.")
            proposal, quoted = proposal_snapshot(database, row)
            quote = Quote.model_validate_json(quoted["breakdown"])
            if (payment["amount_paise"], payment["currency"]) != (
                int(quote.installment * 100),
                quote.currency,
            ):
                raise BusinessError(
                    "RECEIPT_MISMATCH", "The receipt does not match the stored installment."
                )
            gates = gate_read(database, row)
            record = database.execute(
                "SELECT decision FROM underwriting WHERE workflow_id=? AND version=?",
                (row["id"], row["version"]),
            ).fetchone()
            if record is None or tuple(gates.get(id_) for id_ in ("G01", "G02", "G03")) != (
                "approve",
                "accept",
                "authorize",
            ):
                raise BusinessError(
                    "APPROVALS_REQUIRED", "Verified approvals and underwriting are required."
                )
            outcome = Decision.model_validate_json(record["decision"]).outcome
            if outcome != Outcome.ELIGIBLE and not (
                outcome == Outcome.REFER_FOR_REVIEW and gates.get("REVIEW") == "approve"
            ):
                raise BusinessError("INELIGIBLE", "The proposal did not pass underwriting.")
            failures = self._failures(database, row["id"])
            if failures >= RECOVERY_LIMIT:
                raise BusinessError(
                    "ISSUANCE_LIMIT", "Use controlled mock reversal for this stalled purchase."
                )
            try:
                if payment["mode"] == PaymentMode.ISSUANCE_FAILURE and failures == 0:
                    raise OSError("synthetic issuance failure")
                if self.fault:
                    self.fault("before_policy_insert")
            except OSError:
                if stage == State.ISSUANCE_PENDING:
                    self.repository.change_state(
                        database, row, stage, State.ISSUANCE_RECOVERY_PENDING
                    )
                current = self.actions.workflow(database, event, owner, stamped=False)
                return {
                    **workflow_result(current),
                    "issuance_failure": True,
                    "failures": failures + 1,
                }
            raw = database.execute(
                "SELECT data FROM products WHERE id=? AND version=?",
                (row["selection_id"], row["selection_version"]),
            ).fetchone()
            product = Product.model_validate_json(raw["data"])
            policy_id = "KAVACH-" + unique_id().upper()
            today = self.actions.clock().date()
            snapshot = {
                "policy_id": policy_id,
                "product": product.model_dump(mode="json"),
                "quote": quote.model_dump(mode="json"),
                "receipt": payment["receipt"],
                "proposal_version": row["version"],
                "proposal": proposal.model_dump(mode="json"),
                "issued": today.isoformat(),
                "start": today.isoformat(),
                "end": expiry(today, product.term_years).isoformat(),
                "wording": self.wording(product),
            }
            database.execute(
                "INSERT INTO policies VALUES (?, ?, ?, ?)",
                (policy_id, row["id"], payment["id"], json.dumps(snapshot)),
            )
            self.repository.change_state(database, row, stage, State.CERTIFICATE_PENDING)
            current = self.actions.workflow(database, event, owner, stamped=False)
            return {**workflow_result(current), "policy_id": policy_id}

        result = self.actions.execute(token, event, "issue", None, apply)
        if self.fault:
            self.fault("after_policy_commit")
        return result

    @staticmethod
    def _failures(database, workflow):
        return database.execute(
            "SELECT COUNT(*) FROM events WHERE workflow_id=? AND kind='issue' "
            "AND json_extract(result,'$.issuance_failure')=1",
            (workflow,),
        ).fetchone()[0]

    def reverse(self, token: str, event: CommandInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            if (
                row["status"] != State.ISSUANCE_RECOVERY_PENDING
                or self._failures(database, row["id"]) < RECOVERY_LIMIT
                or database.execute(
                    "SELECT 1 FROM policies WHERE workflow_id=?", (row["id"],)
                ).fetchone()
            ):
                raise BusinessError(
                    "REVERSAL_DENIED", "The purchase does not qualify for simulated reversal."
                )
            altered = database.execute(
                "UPDATE payments SET status='REVERSED' WHERE workflow_id=? AND status='SUCCESS'",
                (row["id"],),
            ).rowcount
            if altered != 1:
                raise BusinessError(
                    "PAYMENT_REQUIRED", "No mock payment is available for reversal."
                )
            self.repository.change_state(
                database, row, State.ISSUANCE_RECOVERY_PENDING, State.REVERSED
            )
            return workflow_result(self.actions.workflow(database, event, owner, stamped=False))

        return self.actions.execute(token, event, "simulated_reversal", None, apply)

    def _owned(self, database, token, thread, policy):
        owner = owner_digest(token)
        self.repository.require_thread(database, thread, owner)
        found = database.execute(
            "SELECT p.*,w.status,w.revision,w.thread_id FROM policies p "
            "JOIN workflows w ON p.workflow_id=w.id JOIN threads t ON w.thread_id=t.id "
            "WHERE p.id=? AND t.owner_id=?",
            (policy, owner),
        ).fetchone()
        if found is None:
            raise BusinessError("OWNERSHIP", "The synthetic policy is unavailable.")
        return found

    def _path(self, policy: str) -> Path:
        if not re.fullmatch(r"KAVACH-[A-F0-9]{32}", policy):
            raise BusinessError("CERTIFICATE_PATH", "The certificate reference is invalid.")
        path = self.certificate_dir / (policy + ".pdf")
        if path.is_symlink() or not path.resolve().is_relative_to(self.certificate_dir):
            raise BusinessError("CERTIFICATE_PATH", "The certificate reference is invalid.")
        return path

    def publish(self, token: str, thread: str, policy: str) -> dict:
        with self.repository.write() as database:
            row = self._owned(database, token, thread, policy)
            snapshot = json.loads(row["snapshot"])
            destination = self._path(policy)
            self.certificate_dir.mkdir(parents=True, exist_ok=True)
            temporary = self.certificate_dir / (policy + "-" + unique_id() + ".tmp")
            try:
                self.render(temporary, snapshot)
                written = temporary.read_bytes()
                if not written.startswith(b"%PDF-"):
                    raise OSError("invalid training certificate")
                os.replace(temporary, destination)
            except OSError:
                temporary.unlink(missing_ok=True)
                raise BusinessError(
                    "CERTIFICATE_PENDING", "Retry training certificate generation."
                ) from None
            digest = hashlib.sha256(written).hexdigest()
            database.execute(
                "INSERT INTO certificates VALUES (?,?,?) ON CONFLICT(policy_id) DO UPDATE "
                "SET sha256=excluded.sha256,published_at=excluded.published_at",
                (policy, digest, self.actions.clock().isoformat()),
            )
            if row["status"] == State.CERTIFICATE_PENDING:
                workflow = self.repository.owned_workflow(
                    database, row["workflow_id"], owner_digest(token)
                )
                self.repository.change_state(
                    database, workflow, State.CERTIFICATE_PENDING, State.ISSUED
                )
            return {"policy_id": policy, "status": State.ISSUED, "sha256": digest}

    def policies(self, token: str, thread: str) -> list[dict]:
        owner = owner_digest(token)
        with self.repository.connection() as database:
            self.repository.require_thread(database, thread, owner)
            rows = database.execute(
                "SELECT p.id,w.status FROM policies p JOIN workflows w ON p.workflow_id=w.id "
                "JOIN threads t ON w.thread_id=t.id WHERE t.owner_id=? ORDER BY p.rowid DESC",
                (owner,),
            ).fetchall()
        return [dict(row) for row in rows]

    def service(self, token: str, thread: str, policy: str) -> dict:
        with self.repository.connection() as database:
            row = self._owned(database, token, thread, policy)
            snapshot = json.loads(row["snapshot"])
            file = database.execute(
                "SELECT 1 FROM certificates WHERE policy_id=?", (policy,)
            ).fetchone()
        return {
            "policy_id": policy,
            "status": row["status"],
            "product": snapshot["product"],
            "coverage": snapshot["product"]["coverage"],
            "premium": snapshot["quote"]["installment"],
            "issued": snapshot["issued"],
            "start": snapshot["start"],
            "end": snapshot["end"],
            "nominees": [
                {"name": item["name"][0] + "***", "share": item["share"]}
                for item in snapshot["proposal"]["nominees"]
            ],
            "certificate_ready": bool(file),
            "disclaimer": DISCLAIMER,
        }

    def words(self, token: str, thread: str, policy: str, question: str) -> dict:
        if len(question) > 500 or not trusted_source_text(question):
            raise BusinessError(
                "UNSAFE_INPUT", "Ask a short wording question without private details."
            )
        with self.repository.connection() as database:
            row = self._owned(database, token, thread, policy)
            snapshot = json.loads(row["snapshot"])
        anchors = re.compile(
            r"\b(?:exclusions?|grace|free-look|waiting|reinstatement|revival|lapse|"
            r"maturity|death|claim|cancel(?:lation)?|surrender|disclosure)\b",
            re.I,
        )
        topics = {item.group().casefold().rstrip("s") for item in anchors.finditer(question)}
        matched = []
        for item in snapshot["wording"]:
            found = {term.group().casefold().rstrip("s") for term in anchors.finditer(item["text"])}
            if topics and topics <= found and trusted_source_text(item["text"]):
                matched.append(item)
        return {
            "product_version": snapshot["product"]["version"],
            "evidence": matched[:3],
            "text": "Frozen policy wording excerpts."
            if matched
            else "Insufficient wording evidence.",
        }

    def certificate(self, token: str, thread: str, policy: str) -> bytes:
        with self.repository.connection() as database:
            row = self._owned(database, token, thread, policy)
            record = database.execute(
                "SELECT sha256 FROM certificates WHERE policy_id=?", (policy,)
            ).fetchone()
            if row["status"] != State.ISSUED or record is None:
                raise BusinessError("CERTIFICATE_PENDING", "The certificate is not ready.")
        try:
            content = self._path(policy).read_bytes()
        except OSError:
            raise BusinessError("CERTIFICATE_PENDING", "Regenerate the certificate.") from None
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise BusinessError("CERTIFICATE_INTEGRITY", "Regenerate the certificate.")
        return content
