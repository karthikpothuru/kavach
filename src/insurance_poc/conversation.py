"""Local signals, guarded structured intent and session state."""

import re
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from insurance_poc.customer import CustomerFields
from insurance_poc.guardrails import safe_profile_update
from insurance_poc.memory import Checkpoint, Ticket
from insurance_poc.rag.requirements import PendingClarification, SearchRequirements, policy_types


class Intent(StrEnum):
    CUSTOMER_ONBOARDING = "CUSTOMER_ONBOARDING"
    NEW_POLICY_SEARCH = "NEW_POLICY_SEARCH"
    MODIFY_POLICY_SEARCH = "MODIFY_POLICY_SEARCH"
    POLICY_FOLLOW_UP = "POLICY_FOLLOW_UP"
    POLICY_COMPARISON = "POLICY_COMPARISON"
    CUSTOMER_PROFILE_QUERY = "CUSTOMER_PROFILE_QUERY"
    CUSTOMER_PROFILE_UPDATE = "CUSTOMER_PROFILE_UPDATE"
    GENERAL_INSURANCE_QUESTION = "GENERAL_INSURANCE_QUESTION"
    RESUME_MEMORY = "RESUME_MEMORY"
    NEW_CONVERSATION = "NEW_CONVERSATION"
    RESET_SESSION = "RESET_SESSION"
    CLEAR_MEMORY = "CLEAR_MEMORY"
    HELP = "HELP"
    STATUS = "STATUS"
    EXIT = "EXIT"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


COMMANDS = {
    "help": Intent.HELP,
    "profile": Intent.CUSTOMER_PROFILE_QUERY,
    "status": Intent.STATUS,
    "resume": Intent.RESUME_MEMORY,
    "new chat": Intent.NEW_CONVERSATION,
    "reset": Intent.RESET_SESSION,
    "clear memory": Intent.CLEAR_MEMORY,
    "exit": Intent.EXIT,
    "quit": Intent.EXIT,
}
COMMAND_LIST = ", ".join(COMMANDS)
DOCUMENT_ID = re.compile(r"\b[A-Z]{3}-[A-Z]{4}-\d{3}\b", re.I)
UIN = re.compile(r"\b[A-Z]{3}\d{3}N\d{2}V\d{2}\b", re.I)
POLICY_REFERENCE = re.compile(rf"{DOCUMENT_ID.pattern}|{UIN.pattern}", re.I)
NEW_SEARCH_COMMAND = re.compile(r"^(?:start\s+(?:a\s+)?)?new search\b", re.I)
SEARCH_VERB = re.compile(r"^(?:find\b|show\b|search\s+for\b)", re.I)
POLICY_SCOPE = re.compile(r"\b(?:policy|policies|life insurance|health|insurance|cover|coverage)\b")
ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}
FACT_LABELS = {
    "grace_days": "Grace period",
    "freelook_days": "Free-look period",
    "waiting_period_days": "Initial waiting period",
    "sample_exclusion": "Sample exclusion",
    "term_years": "Term",
    "sum_assured_inr": "Coverage",
}
FACT_WORDS = {
    "grace_days": r"\bgrace\b",
    "freelook_days": r"\bfree[- ]?look\b",
    "waiting_period_days": r"\bwaiting\b",
    "sample_exclusion": r"\bexclusions?\b",
    "term_years": r"\b(?:term|duration|length)\b",
    "sum_assured_inr": r"\b(?:coverage|sum (?:assured|insured))\b",
}
GENERAL = {
    "grace_days": "A grace period is additional time after a premium due date to make payment.",
    "freelook_days": "A free-look period gives a policyholder time to review a new policy.",
    "waiting_period_days": "A waiting period is an interval before specified coverage can start.",
    "sample_exclusion": "An exclusion describes circumstances a policy does not cover.",
    "term_years": "A policy term is the period for which the insurance contract applies.",
    "sum_assured_inr": "The sum assured is a stated amount used to determine a policy benefit.",
}


class IntentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Intent


@dataclass
class Session:
    ticket: Ticket
    profile: CustomerFields = field(default_factory=CustomerFields)
    requirements: SearchRequirements | None = None
    shown: tuple[str, ...] = ()
    selected: str | None = None
    intent: Intent | None = None
    recent: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    turns: int = 0
    checkpoint: Checkpoint | None = None
    historical: Checkpoint | None = None
    pending_history: Checkpoint | None = None
    clarification: PendingClarification | None = None
    confirmation: str | None = None
    outcome: str = "discussion"
    unresolved: bool = False


def fact_fields(text: str) -> tuple[str, ...]:
    return tuple(key for key, pattern in FACT_WORDS.items() if re.search(pattern, text, re.I))


def starts_new_search(text: str) -> bool:
    clean = text.strip().casefold()
    return bool(
        NEW_SEARCH_COMMAND.match(clean)
        or (SEARCH_VERB.match(clean) and (POLICY_SCOPE.search(clean) or policy_types(clean)))
    )


def local_intent(text: str, session: Session) -> Intent:
    clean = text.casefold().replace("-", " ")
    if safe_profile_update(text):
        return Intent.CUSTOMER_PROFILE_UPDATE
    if re.search(r"\b(?:compare|comparison|contrast)\b", clean):
        return Intent.POLICY_COMPARISON
    if POLICY_REFERENCE.search(text):
        return Intent.POLICY_FOLLOW_UP
    if session.shown and re.search(
        r"\b(first|second|third|fourth|fifth|previous|its|that|it|premium|claims?)\b", clean
    ):
        return Intent.POLICY_FOLLOW_UP
    if starts_new_search(clean):
        return Intent.NEW_POLICY_SEARCH
    if session.requirements and re.search(
        r"\b(?:increase|decrease|raise|lower|change|switch|minimum|maximum|instead)\b",
        clean,
    ):
        return Intent.MODIFY_POLICY_SEARCH
    if session.shown and fact_fields(clean) and "policy" not in clean and "years" not in clean:
        return Intent.POLICY_FOLLOW_UP
    if re.match(r"^(?:what is|what are|define|explain)\b", clean) and fact_fields(clean):
        return Intent.GENERAL_INSURANCE_QUESTION
    if policy_types(clean) or POLICY_SCOPE.search(clean):
        return Intent.NEW_POLICY_SEARCH
    return Intent.OUT_OF_SCOPE


def references(
    text: str, session: Session, *, comparison: bool, uin_to_id: dict[str, str]
) -> tuple[str, ...]:
    # An unknown UIN remains an unresolved reference and cannot select a previous result.
    explicit_references = (match[0].upper() for match in POLICY_REFERENCE.finditer(text))
    ids = [uin_to_id.get(reference, reference) for reference in explicit_references]
    clean = text.casefold()
    first_two = comparison and bool(re.search(r"\bfirst two\b", clean))
    positions = [
        ORDINALS[match[0]] for match in re.finditer(r"\b(first|second|third|fourth|fifth)\b", clean)
    ]
    if first_two:
        positions = list(dict.fromkeys([0, 1, *positions]))
    if any(position >= len(session.shown) for position in positions):
        return ()
    ids.extend(session.shown[position] for position in positions)
    if not ids and session.shown:
        if comparison:
            ids = list(session.shown[:2])
        elif session.selected:
            ids = [session.selected]
        elif len(session.shown) == 1:
            ids = [session.shown[0]]
    return tuple(dict.fromkeys(ids))
