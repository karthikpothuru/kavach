"""Idempotent training policy issuance, PDF publication and read-only servicing."""

import hashlib
import json
import os
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from insurance_poc.guardrails import trusted_source_text
from kavach.actions import BusinessActions, CommandInput, workflow_result
from kavach.approvals import gate_read
from kavach.domain import BusinessError, CustomerInput, Product, State
from kavach.presentation import CATEGORY_NAMES, rider_labels
from kavach.proposal import CategoryProposalSnapshot, HEALTH_NOTICE, Quote, owned_profile, proposal_snapshot
from kavach.purchase import PaymentMode
from kavach.repository import owner_digest, unique_id
from kavach.underwriting import Decision, Outcome

DISCLAIMER = (
    "Synthetic certificate issued for training and demonstration purposes only. "
    "This document is not a legally binding insurance contract and does not provide actual insurance coverage."
)
RECOVERY_LIMIT = 3

ISSUED_REFERENCE = re.compile(r"\bKAVACH-[0-9A-F]{32}\b", re.I)
ISSUED_REQUEST = re.compile(
    r"\b(?:my issued policy|my policy number|my certificate|my nominee|my premium|my coverage|"
    r"my sum assured|my payment frequency|my policy (?:term|premium|coverage|installment)|issued policy wording|(?:my|the|this) issued policy)\b",
    re.I,
)
CHANGE_REQUEST = re.compile(
    r"\b(?:change|edit|replace|update|cancel|endorse|purchase|buy|pay|select|approve|authorize|ignore)\b",
    re.I,
)
WORDING_TOPIC = re.compile(
    r"\b(?:exclusions?|grace|free[-\s]+look|waiting|reinstatement|revival|lapse|"
    r"maturity|death|claim|cancel(?:lation)?|surrender|disclosure)\b",
    re.I,
)


def wording_topics(text: str) -> set[str]:
    return {
        re.sub(r"[-\s]+", "-", token.group().casefold().rstrip("s"))
        for token in WORDING_TOPIC.finditer(text)
    }


def expiry(start: date, term: int) -> date:
    try:
        return start.replace(year=start.year + term)
    except ValueError:
        return start.replace(year=start.year + term, day=28)


CERTIFICATE_TITLE = "KAVACH Insurance Certificate"

def benefits(wording: list[dict]) -> list[dict]:
    labels = {"Claim/Death rule": "Catalogue benefit wording", "Maturity/Renewal rule": "Catalogue maturity or renewal wording",
              "Initial waiting period": "Catalogue waiting period", "Sample exclusion": "Catalogue sample exclusion"}
    supplied = {}
    for excerpt in wording:
        pieces = re.split(r"\s*(Claim/Death rule|Maturity/Renewal rule|Grace period|Free-look period|Initial waiting period|Sample exclusion):\s*",
                          " ".join(excerpt["text"].split()))
        for field, value in zip(pieces[1::2], pieces[2::2], strict=True):
            if field in labels and value and trusted_source_text(value):
                supplied.setdefault(field, {"label": labels[field], "text": value})
    return [supplied[field] for field in labels if field in supplied]


def render_certificate(path: Path, snapshot: dict) -> None:
    document = SimpleDocTemplate(
        str(path),
        title=CERTIFICATE_TITLE,
        author="KAVACH",
        pagesize=A4,
        invariant=1,
        topMargin=104,
        bottomMargin=82,
        leftMargin=46,
        rightMargin=46,
    )
    navy = colors.HexColor("#162b41")
    teal = colors.HexColor("#14645f")
    muted = colors.HexColor("#45596b")
    pale = colors.HexColor("#eff5f6")
    body = ParagraphStyle("Value", fontSize=10, leading=14, textColor=navy, splitLongWords=True)
    label = ParagraphStyle("Label", parent=body, fontName="Helvetica-Bold")
    section = ParagraphStyle(
        "Section",
        parent=label,
        fontSize=12,
        leading=16,
        textColor=teal,
        keepWithNext=True,
        spaceAfter=4,
    )
    footnote = ParagraphStyle("Footer", parent=body, fontSize=9, leading=12, textColor=muted)
    product, quote = snapshot["product"], snapshot["quote"]
    insured = snapshot.get("insured", {})
    nominees = snapshot["proposal"]["nominees"]

    def paragraph(value, style=body):
        return Paragraph(escape(str(value)) if value is not None else "Not recorded", style)

    def table(rows, widths, *, headings=False):
        cells = [
            [
                paragraph(
                    value,
                    label if (headings and index == 0) or (not headings and col == 0) else body,
                )
                for col, value in enumerate(row)
            ]
            for index, row in enumerate(rows)
        ]
        result = Table(
            cells, colWidths=widths, repeatRows=int(headings), splitInRow=1, hAlign="LEFT"
        )
        result.setStyle(
            TableStyle(
                [
                    ("ROWBACKGROUNDS", (0, 0), (-1, -1), [pale, colors.white]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        return result

    coverage = [
        ("Sum assured", f"INR {product['coverage']:,}"),
        ("Policy term", f"{product['term_years']} years"),
        ("Payment frequency", quote["request"]["frequency"].title()),
        ("Simulated premium", f"INR {quote['installment']} per installment"),
        ("Riders", rider_labels(quote["request"]["riders"])),
        ("Simulated payment reference", snapshot["receipt"]),
    ]
    if (payment_term := product.get("premium_payment_term_years")) is not None:
        if product["policy_type"] != "health_indemnity":
            coverage.insert(2, ("Premium payment term", f"{payment_term} years"))
    category = snapshot.get("category")
    if category:
        kind = category["kind"]
        rating = quote["rating"]
        coverage[0] = (
            {"health_indemnity": "Sum insured", "critical_illness": "Fixed benefit amount",
             "ulip": "Life coverage"}.get(kind, "Sum assured"),
            coverage[0][1],
        )
        if kind in {"whole_life", "health_indemnity"}:
            coverage[1] = ("Catalogue rating term", coverage[1][1])
        if kind != "health_indemnity":
            coverage.insert(2, ("Premium payment term", f"{rating['payment_years']} years"))
    sections = (
        (
            "Policy details",
            [
                ("Policy ID", snapshot["policy_id"]),
                ("Product ID", product["doc_id"]),
                ("Catalogue UIN", product["uin"]),
                ("Synthetic insurer", product["insurer"]),
                ("Issue date", snapshot["issued"]),
                ("Commencement date", snapshot["start"]),
                ("Expiry date", snapshot["end"]),
            ],
        ),
        (
            "Insured person",
            [
                ("Full name", insured.get("name")),
                ("Date of birth", insured.get("dob")),
                ("Age at issuance", insured.get("age")),
                ("Country", insured.get("country")),
            ],
        ),
        ("Coverage and payment", coverage),
    )
    content = []
    if category:
        content.extend([paragraph(CATEGORY_NAMES[category["kind"]], section), Spacer(1, 5)])
    for heading, rows in sections:
        content.extend(
            [paragraph(heading, section), table(rows, [166, document.width - 166]), Spacer(1, 10)]
        )
    if nominees or not category:
        content.extend([
            paragraph("Nominee designation", section),
            table(
                [("Name", "Relationship", "Allocation")]
                + [
                    (item["name"], item.get("relationship"), f"{item['share']}%")
                    for item in nominees
                ],
                [document.width - 215, 132, 83],
                headings=True,
            ),
        ])
    if category:
        items = [("Source", f"{product['doc_id']} · {product['uin']}")]
        if kind == "whole_life":
            items.append(("Simulated coverage ends at age 100", snapshot["end"]))
        if kind == "health_indemnity":
            if snapshot.get("validity_years"):
                items.append(("Initial validity", HEALTH_NOTICE))
            items.append(("Cover configuration", "Individual insured profile"))
        if kind == "ulip":
            items += [
                (label, f"INR {rating[key]}") for label, key in (
                    ("Annual contribution", "annual_contribution"), ("Annual life cover charge", "annual_base"),
                    ("Annual rider cost", "annual_riders"), ("Illustrative allocation charge", "annual_allocation_charge"),
                    ("Illustrative administration charge", "annual_administration"),
                    ("Net illustrative allocation", "annual_net_investment"),
                )
            ]
        else:
            items.extend((item["label"], item["text"]) for item in category["benefits"])
        content.extend([Spacer(1, 12), paragraph("Product details", section), table(items, [166, document.width - 166])])

    def frame(canvas, doc):
        _, height = A4
        canvas.setFillColor(navy)
        canvas.rect(0, height - 90, A4[0], 90, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 24)
        canvas.drawString(46, height - 53, CERTIFICATE_TITLE)
        canvas.setStrokeColor(teal)
        canvas.line(46, 71, A4[0] - 46, 71)
        footer = paragraph(DISCLAIMER, footnote)
        _, footer_height = footer.wrap(doc.width, 54)
        footer.drawOn(canvas, 46, 64 - footer_height)
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(A4[0] - 46, 26, f"Page {doc.page}")

    document.build(content, onFirstPage=frame, onLaterPages=frame)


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
            decision = Decision.model_validate_json(record["decision"])
            if decision.outcome != Outcome.ELIGIBLE and not (
                decision.outcome == Outcome.REFER_FOR_REVIEW and gates.get("REVIEW") == "approve"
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
            profile = owned_profile(database, row["customer_id"], owner)
            if profile["revision"] != quoted["customer_revision"]:
                raise BusinessError(
                    "PROFILE_CHANGED", "The insured profile no longer matches the authorized quote."
                )
            customer = CustomerInput.model_validate_json(profile["profile"])
            category = isinstance(proposal, CategoryProposalSnapshot)
            if category and (decision.quote != quote or decision.ruleset != proposal.capability.underwriting_version):
                raise BusinessError("UNDERWRITING_REQUIRED", "Use the approved category underwriting snapshot.")
            wording = self.wording(product)
            end = proposal.coverage_end if category and proposal.coverage_end else expiry(today, product.term_years)
            if quote.validity_years == 1:
                end = expiry(today, 1)
            snapshot = {
                **({"validity_years": 1, "catalogue_term_years": product.term_years} if quote.validity_years else {}),
                "policy_id": policy_id,
                "product": product.model_dump(mode="json"),
                "quote": quote.model_dump(mode="json"),
                "receipt": payment["receipt"],
                "proposal_version": row["version"],
                "proposal": proposal.model_dump(mode="json"),
                "insured": {
                    "name": f"{customer.first_name} {customer.last_name}",
                    "dob": customer.dob.isoformat(),
                    "age": customer.age_on(today),
                    "country": customer.country,
                },
                "issued": today.isoformat(),
                "start": today.isoformat(),
                "end": end.isoformat(),
                "wording": wording,
            }
            if category:
                snapshot["category"] = {
                    "kind": proposal.capability.kind, "template_version": proposal.capability.certificate_version,
                    "source_ref": proposal.capability.source_ref, "decision": decision.model_dump(mode="json"),
                    "benefits": benefits(wording),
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
            saved = database.execute("SELECT sha256 FROM certificates WHERE policy_id=?", (policy,)).fetchone()
            if saved and destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == saved["sha256"]:
                return {"policy_id": policy, "status": State.ISSUED, "sha256": saved["sha256"]}
            self.certificate_dir.mkdir(parents=True, exist_ok=True)
            temporary = self.certificate_dir / (policy + "-" + unique_id() + ".tmp")
            try:
                self.render(temporary, snapshot)
                written = temporary.read_bytes()
                if not written.startswith(b"%PDF-"):
                    raise OSError("invalid training certificate")
                if saved and hashlib.sha256(written).hexdigest() != saved["sha256"]:
                    temporary.unlink(missing_ok=True)
                    raise BusinessError("CERTIFICATE_INTEGRITY", "Restore the original certificate from its verified backup.")
                os.replace(temporary, destination)
            except OSError:
                temporary.unlink(missing_ok=True)
                raise BusinessError(
                    "CERTIFICATE_PENDING", "Retry training certificate generation."
                ) from None
            digest = hashlib.sha256(written).hexdigest()
            database.execute(
                "INSERT INTO certificates VALUES (?,?,?) ON CONFLICT(policy_id) DO NOTHING",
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
                "SELECT p.id,w.status,w.selection_id AS product_id, "
                "json_extract(p.snapshot,'$.issued') AS issued "
                "FROM policies p JOIN workflows w ON p.workflow_id=w.id "
                "JOIN threads t ON w.thread_id=t.id WHERE t.owner_id=? AND w.status='ISSUED' "
                "ORDER BY p.rowid DESC",
                (owner,),
            ).fetchall()
        return [dict(row) for row in rows]

    def service(self, token: str, thread: str, policy: str) -> dict:
        with self.repository.read() as database:
            row = self._owned(database, token, thread, policy)
            snapshot = json.loads(row["snapshot"])
            file = database.execute(
                "SELECT 1 FROM certificates WHERE policy_id=?", (policy,)
            ).fetchone()
        category = snapshot.get("category")
        return {
            "policy_id": policy,
            "status": row["status"],
            "product": snapshot["product"],
            "coverage": snapshot["product"]["coverage"],
            "premium": snapshot["quote"]["installment"],
            "issued": snapshot["issued"],
            "start": snapshot["start"],
            "end": snapshot["end"],
            **({"validity": HEALTH_NOTICE, "expired": self.actions.clock().date().isoformat() >= snapshot["end"]}
               if snapshot.get("validity_years") else {}),
            "nominees": [
                {"name": item["name"][0] + "***", "share": item["share"]}
                for item in snapshot["proposal"]["nominees"]
            ],
            "certificate_ready": bool(file),
            "disclaimer": DISCLAIMER,
            **({"category": category["kind"], "catalogue_term_years": snapshot["quote"]["request"]["term_years"],
                "coverage_end": snapshot["end"], "rating": snapshot["quote"]["rating"], "benefits": category["benefits"]}
               if category else {}),
        }

    def words(self, token: str, thread: str, policy: str, question: str) -> dict:
        if len(question) > 500 or not trusted_source_text(question):
            raise BusinessError(
                "UNSAFE_INPUT", "Ask a short wording question without private details."
            )
        with self.repository.connection() as database:
            row = self._owned(database, token, thread, policy)
            snapshot = json.loads(row["snapshot"])
        topics = wording_topics(question)
        matched = [
            item
            for item in snapshot["wording"]
            if topics
            and topics <= wording_topics(item["text"])
            and trusted_source_text(item["text"])
        ]
        return {
            "product_version": snapshot["product"]["version"],
            "evidence": matched[:3],
            "text": "Frozen policy wording excerpts."
            if matched
            else "Insufficient wording evidence.",
        }

    def chat_answer(
        self,
        token: str,
        thread: str,
        workflow: dict | None,
        question: str,
        *,
        selected_policy: str | None = None,
    ) -> dict:
        if len(question) > 500 or not trusted_source_text(question):
            raise BusinessError(
                "UNSAFE_INPUT", "Ask a short policy question without private details."
            )
        if CHANGE_REQUEST.search(question) and not re.search(
            r"\b(?:cancellation|amount to pay|pay frequency)\b", question, re.I
        ):
            return {
                "outcome": "DENIED",
                "text": "Issued policy chat is read-only. Open a new conversation for a new enquiry.",
            }
        references = {item.group().upper() for item in ISSUED_REFERENCE.finditer(question)}
        with self.repository.read() as database:
            owner = owner_digest(token)
            self.repository.require_thread(database, thread, owner)
            owned = database.execute(
                "SELECT p.id,p.workflow_id,p.snapshot FROM policies p JOIN workflows w ON w.id=p.workflow_id "
                "JOIN threads t ON t.id=w.thread_id WHERE t.owner_id=? AND w.status='ISSUED' ORDER BY p.rowid DESC",
                (owner,),
            ).fetchall()
            if references:
                if len(references) != 1:
                    return {
                        "outcome": "CLARIFY",
                        "text": "Please choose one issued policy from My policies.",
                    }
                selected = next((row for row in owned if row["id"] in references), None)
            elif selected_policy:
                selected = next((row for row in owned if row["id"] == selected_policy), None)
            elif workflow and workflow["status"] == State.ISSUED:
                selected = next(
                    (row for row in owned if row["workflow_id"] == workflow["workflow_id"]), None
                )
            else:
                if len(owned) > 1:
                    return {
                        "outcome": "CLARIFY",
                        "text": "You have multiple issued policies. Choose one from My policies and include its policy number.",
                    }
                selected = owned[0] if owned else None
        if selected is None:
            return {
                "outcome": "UNAVAILABLE",
                "text": "An issued policy is unavailable in this conversation.",
            }
        snapshot = json.loads(selected["snapshot"])
        product = snapshot["product"]
        if snapshot.get("validity_years") and re.search(
            r"\b(?:auto[- ]?)?renew(?:s|ed|ing|al|als)?\b", question, re.I
        ):
            return {
                "outcome": "GROUNDED",
                "text": (
                    "This Health Indemnity policy does not renew automatically. "
                    f"Initial coverage is for one year and expires at the start of {snapshot['end']}. "
                    "Annual renewal is handled outside KAVACH. This simulation cannot process renewals."
                ),
            }
        if snapshot.get("validity_years") and re.search(
            r"\b(?:validity|valid|renewable|expiration|expiry|expires|term|duration|years|end|expired)\b", question, re.I
        ):
            status = "Expired" if self.actions.clock().date().isoformat() >= snapshot["end"] else "In force"
            return {"outcome": "GROUNDED", "text": (
                f"{status}. Starts {snapshot['start']}. Expires {snapshot['end']} (exclusive). "
                f"Catalogue rating term {product['term_years']} years. {HEALTH_NOTICE}"
            )}
        topics = wording_topics(question)
        if topics:
            matches = [
                row
                for row in snapshot["wording"]
                if row.get("doc_id") == product["doc_id"]
                and row.get("uin") == product["uin"]
                and topics <= wording_topics(row["text"])
                and trusted_source_text(row["text"])
            ]
            return {
                "outcome": "GROUNDED" if matches else "UNAVAILABLE",
                "text": "Here is the wording saved with your issued policy."
                if matches
                else "The exact wording is unavailable for this issued policy. Check the original wording or certificate.",
                "evidence": matches[:3],
            }
        text = question.casefold()
        answers = []
        if re.search(r"\b(?:number|identifier|reference|id)\b", text):
            answers.append(f"Policy number {snapshot['policy_id']}.")
        if re.search(r"\b(?:term|duration|years)\b", text):
            if snapshot.get("validity_years"):
                answers.append(HEALTH_NOTICE)
            else:
                answers.append(f"Policy term {product['term_years']} years.")
        if re.search(r"\b(?:coverage|sum assured|sum insured)\b", text):
            answers.append(f"Coverage INR {product['coverage']:,}.")
        if re.search(
            r"\b(?:premium|frequency|installment|monthly|annually|annual|amount to pay)\b", text
        ):
            quote = snapshot["quote"]
            answers.append(
                f"Payment frequency {quote['request']['frequency']}. Simulated installment INR {quote['installment']}."
            )
        if re.search(
            r"\b(?:date|dates|issue|issued|start|end|expiry|expires|commencement)\b", text
        ):
            answers.append(
                f"Issued {snapshot['issued']}. Starts {snapshot['start']}. Ends {snapshot['end']}."
            )
        if re.search(r"\bnominees?\b", text):
            nominees = snapshot["proposal"]["nominees"]
            shares = ", ".join(f"{row['name'][0]}*** ({row['share']}%)" for row in nominees)
            answers.append(
                f"Nominee allocations {shares}." if shares else "No nominee is recorded."
            )
        if re.search(r"\binsured\b", text):
            insured = snapshot.get("insured", {}).get("name", "")
            masked = " ".join(name[0] + "***" for name in insured.split())
            answers.append(f"Insured {masked}." if masked else "The insured name is unavailable.")
        return {
            "outcome": "AUTHORIZED" if answers else "CLARIFY",
            "text": " ".join(answers)
            or "Ask for the policy number, coverage, premium, dates, nominees or policy wording.",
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
