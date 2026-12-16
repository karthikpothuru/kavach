"""Budget policy evidence and render only validated policy facts."""

import json
from dataclasses import dataclass, field

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

from insurance_poc.config import Settings
from insurance_poc.conversation import FACT_LABELS
from insurance_poc.guardrails import trusted_source_text
from insurance_poc.rag.requirements import SearchRequirements

DISCLAIMER = "Synthetic insurance training data. For education only."


class PolicyFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    uin: str
    term_years: int
    sum_assured_inr: int
    grace_days: int
    freelook_days: int
    waiting_period_days: int
    sample_exclusion: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_id} | UIN: {self.uin}]"


class GroundedResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facts: list[PolicyFact]


class EvidenceQuote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    doc_id: str
    uin: str
    page_start: int
    page_end: int
    section: str
    quote: str = Field(min_length=12, max_length=600)


class PDFResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quotes: list[EvidenceQuote] = Field(max_length=6)


@dataclass(frozen=True)
class Context:
    payload: dict
    estimated_tokens: int
    documents: tuple[Document, ...]
    chunks: dict[str, dict] = field(default_factory=dict)


def tokens(value: str) -> int:
    # Conservatively budget one token per UTF-8 byte without relying on a model-specific tokenizer.
    return len(value.encode("utf-8"))


def policy_fact(doc: Document) -> PolicyFact:
    return PolicyFact.model_validate({key: doc.metadata[key] for key in PolicyFact.model_fields})


def build_context(
    config: Settings,
    operation: str,
    evidence: list[Document],
    requirements: SearchRequirements | None,
    recent: list[str],
    history: str | None,
    chunks: tuple[Document, ...] = (),
    question: str | None = None,
) -> Context:
    budget = config.context.max_context_tokens - config.llm.max_output_tokens - 400
    payload = {"operation": operation, "evidence": []}
    selected = []

    def size() -> int:
        return tokens(json.dumps(payload, ensure_ascii=False))

    if requirements:
        payload["constraints"] = requirements.model_dump(exclude_none=True)
    if size() > budget:
        return Context({}, 0, ())

    for doc in evidence:
        fact = policy_fact(doc).model_dump()
        insurer = doc.metadata["insurer_name"]
        display = doc.metadata["policy_type_display"]
        if not all(map(trusted_source_text, (insurer, display, fact["sample_exclusion"]))):
            continue
        policy = {"facts": fact, "insurer": insurer, "type": display}
        payload["evidence"].append(policy)
        if size() > budget:
            payload["evidence"].pop()
            break
        selected.append(doc)
    if question and trusted_source_text(question):
        payload["question"] = question
        if size() > budget:
            payload.pop("question")
    selected_chunks = {}
    selected_ids = {doc.metadata["doc_id"] for doc in selected}
    if chunks:
        payload["pdf_evidence"] = []
    share = (budget - size()) // max(len(selected_ids), 1)
    used: dict[str, int] = {}
    for chunk in chunks:
        meta = chunk.metadata
        body = " ".join(chunk.page_content[meta["prefix_length"] :].split())
        if (
            meta["doc_id"] not in selected_ids
            or chunk.id in selected_chunks
            or not trusted_source_text(body)
            or any(
                unit["doc_id"] == meta["doc_id"] and (body in unit["text"] or unit["text"] in body)
                for unit in selected_chunks.values()
            )
        ):
            continue
        unit = {
            "chunk_id": chunk.id,
            "doc_id": meta["doc_id"],
            "uin": meta["uin"],
            "page_start": meta["page_start"],
            "page_end": meta["page_end"],
            "section": meta["section_name"],
            "text": body,
        }
        policy_id = meta["doc_id"]
        unit_size = tokens(json.dumps(unit, ensure_ascii=False)) + 2
        if question and len(selected_ids) > 1 and used.get(policy_id, 0) + unit_size > share:
            continue
        payload["pdf_evidence"].append(unit)
        if size() > budget:
            payload["pdf_evidence"].pop()
            continue
        selected_chunks[chunk.id] = unit
        used[policy_id] = used.get(policy_id, 0) + unit_size
    for doc, policy in zip(selected, payload["evidence"], strict=True):
        if not chunks and trusted_source_text(doc.page_content):
            policy["wording"] = doc.page_content
            if size() > budget:
                policy.pop("wording")
    distinct = list(dict.fromkeys(reversed(recent)))
    for message in distinct:
        if not trusted_source_text(message):
            continue
        payload.setdefault("recent_signals", []).append(message)
        if size() > budget:
            payload["recent_signals"].pop()
            break
    if (
        history
        and trusted_source_text(history)
        and tokens(history) <= config.context.max_memory_tokens
    ):
        payload["historical_preferences"] = history
        if size() > budget:
            payload.pop("historical_preferences")
    return Context(payload, size(), tuple(selected), selected_chunks)


def validate_grounded(output: GroundedResult, docs: tuple[Document, ...]) -> bool:
    return output.facts == [policy_fact(doc) for doc in docs]


def validate_pdf_quotes(result: PDFResult, context: Context) -> bool:
    seen = set()
    for quote in result.quotes:
        evidence = context.chunks.get(quote.chunk_id)
        citation = quote.model_dump(exclude={"quote"})
        if (
            evidence is None
            or any(evidence[key] != value for key, value in citation.items())
            or not trusted_source_text(quote.quote)
            or quote.quote not in evidence["text"]
            or (quote.doc_id, quote.quote) in seen
        ):
            return False
        seen.add((quote.doc_id, quote.quote))
    return True


def render_pdf_quote(quote: EvidenceQuote) -> str:
    pages = str(quote.page_start)
    if quote.page_end != quote.page_start:
        pages += f"–{quote.page_end}"
    section = f" | Section: {quote.section}" if quote.section else ""
    return f"> {quote.quote}\n\n[{quote.doc_id} | UIN: {quote.uin} | Page: {pages}{section}]"


def render_facts(doc: Document, fields: tuple[str, ...] = ()) -> str:
    fact = policy_fact(doc)
    if not fields:
        fields = (
            "term_years",
            "sum_assured_inr",
            "grace_days",
            "freelook_days",
            "waiting_period_days",
            "sample_exclusion",
        )
    values = {
        "term_years": f"{fact.term_years} years",
        "sum_assured_inr": f"INR {fact.sum_assured_inr:,}",
        "grace_days": f"{fact.grace_days} days",
        "freelook_days": f"{fact.freelook_days} days",
        "waiting_period_days": f"{fact.waiting_period_days} days",
        "sample_exclusion": fact.sample_exclusion,
    }
    return f"**{doc.metadata['insurer_name']}** {fact.citation}\n\n" + "\n".join(
        f"- {FACT_LABELS[key]}: {values[key]}" for key in fields
    )
