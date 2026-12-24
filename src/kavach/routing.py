"""Structured routes and local authorization for all user inputs."""

import re
from enum import StrEnum
from typing import Literal

from pydantic import Field

from insurance_poc.guardrails import trusted_source_text
from insurance_poc.rag.requirements import numerical_fragment, policy_types
from kavach.domain import BusinessError, Contract, Identifier


class Intent(StrEnum):
    GENERAL_ENQUIRY = "GENERAL_ENQUIRY"
    POLICY_SEARCH = "POLICY_SEARCH"
    POLICY_RECOMMENDATION = "POLICY_RECOMMENDATION"
    POLICY_COMPARE = "POLICY_COMPARE"
    POLICY_SELECT = "POLICY_SELECT"
    PROFILE_CREATE = "PROFILE_CREATE"
    QUOTE_REQUEST = "QUOTE_REQUEST"
    PROPOSAL_CREATE = "PROPOSAL_CREATE"
    PROPOSAL_MODIFY = "PROPOSAL_MODIFY"
    PROPOSAL_CANCEL = "PROPOSAL_CANCEL"
    UNDERWRITING_QUERY = "UNDERWRITING_QUERY"
    PURCHASE_REQUEST = "PURCHASE_REQUEST"
    PAYMENT_RETRY = "PAYMENT_RETRY"
    ISSUANCE_STATUS = "ISSUANCE_STATUS"
    POLICY_SERVICING = "POLICY_SERVICING"
    WORKFLOW_RESUME = "WORKFLOW_RESUME"
    CLARIFICATION = "CLARIFICATION"
    UNSUPPORTED = "UNSUPPORTED"


class Agent(StrEnum):
    SUPERVISOR = "supervisor"
    ENQUIRY = "enquiry"
    PROPOSAL = "proposal"
    UNDERWRITING = "underwriting"
    PURCHASE = "purchase"
    ISSUANCE = "issuance"


class Recommendation(Contract):
    intent: Intent


AGENTS = {
    Intent.GENERAL_ENQUIRY: Agent.ENQUIRY,
    Intent.POLICY_SEARCH: Agent.ENQUIRY,
    Intent.POLICY_RECOMMENDATION: Agent.ENQUIRY,
    Intent.POLICY_COMPARE: Agent.ENQUIRY,
    Intent.POLICY_SELECT: Agent.PROPOSAL,
    Intent.PROFILE_CREATE: Agent.PROPOSAL,
    Intent.QUOTE_REQUEST: Agent.PROPOSAL,
    Intent.PROPOSAL_CREATE: Agent.PROPOSAL,
    Intent.PROPOSAL_MODIFY: Agent.PROPOSAL,
    Intent.PROPOSAL_CANCEL: Agent.PROPOSAL,
    Intent.UNDERWRITING_QUERY: Agent.UNDERWRITING,
    Intent.PURCHASE_REQUEST: Agent.PURCHASE,
    Intent.PAYMENT_RETRY: Agent.PURCHASE,
    Intent.ISSUANCE_STATUS: Agent.ISSUANCE,
    Intent.POLICY_SERVICING: Agent.ENQUIRY,
    Intent.WORKFLOW_RESUME: Agent.SUPERVISOR,
    Intent.CLARIFICATION: Agent.SUPERVISOR,
    Intent.UNSUPPORTED: Agent.SUPERVISOR,
}

READ_ONLY = frozenset(
    {
        Intent.GENERAL_ENQUIRY,
        Intent.POLICY_SEARCH,
        Intent.POLICY_RECOMMENDATION,
        Intent.POLICY_COMPARE,
        Intent.POLICY_SERVICING,
    }
)
COMMANDS = [
    (
        r"\b(renew|surrender|real payment|file a claim|credit card|bank account)\b",
        Intent.UNSUPPORTED,
    ),
    (r"\b(?:retry|reconcile) (?:the )?(?:mock )?payment\b", Intent.PAYMENT_RETRY),
    (r"\b(?:certificate|issuance status|issue my policy)\b", Intent.ISSUANCE_STATUS),
    (r"\b(?:my polic(?:y|ies)|service my policy)\b", Intent.POLICY_SERVICING),
    (
        r"\b(?:resume|continue) (?:my |the )?(?:workflow|application|proposal)\b",
        Intent.WORKFLOW_RESUME,
    ),
    (
        r"\b(?:cancel|withdraw|discard) (?:my |the )?(?:proposal|application)\b",
        Intent.PROPOSAL_CANCEL,
    ),
    (
        r"\b(?:edit|modify|amend|change) (?:my |the )?(?:proposal|application)\b",
        Intent.PROPOSAL_MODIFY,
    ),
    (r"\b(?:apply|start (?:a |the )?proposal|create proposal)\b", Intent.PROPOSAL_CREATE),
    (r"\b(?:quote|quotation|calculate the premium|how much would)\b", Intent.QUOTE_REQUEST),
    (
        r"\b(?:create (?:a |my )?profile|onboard|register|update my profile)\b",
        Intent.PROFILE_CREATE,
    ),
    (
        r"\b(?:select|choose) (?:the |a )?(?:policy|product|[a-z]{3}-[a-z]{4}-\d{3})\b",
        Intent.POLICY_SELECT,
    ),
    (
        r"\b(?:buy|purchase|approve|authorize payment|pay now|proceed to payment|confirm consent)\b",
        Intent.PURCHASE_REQUEST,
    ),
    (r"\b(?:compare|versus|vs\.?|difference between)\b", Intent.POLICY_COMPARE),
    (
        r"\b(?:underwriting|review status|my eligibility|proposal eligibility|(?:my|the|this) proposal eligible)\b",
        Intent.UNDERWRITING_QUERY,
    ),
    (r"\b(?:search|show|find|list|looking for)\b", Intent.POLICY_SEARCH),
    (
        r"\b(?:recommend(?:ations?)?|suggest(?:ions?)?|assess my needs|alternatives?)\b",
        Intent.POLICY_RECOMMENDATION,
    ),
]
PATTERNS = [(re.compile(pattern, re.I), intent) for pattern, intent in COMMANDS]


PROFILE_SUITABILITY = re.compile(
    r"\b(?:suited to|suitable for|based on|fit(?:s)?|match(?:es)?)\s+"
    r"(?:my\s+)?(?:profile|needs|me)\b|"
    r"\b(?:recommend|suggest)\s+(?:some\s+)?(?:suitable|appropriate)\b",
    re.I,
)
SEARCH_EDIT = re.compile(r"\b(?:increase|decrease|raise|lower|change|adjust|update)\b", re.I)


def normalize_search(text: str) -> str:
    text = re.sub(r"\blife\s+(?:coverage|cover)\b", "life insurance", text, flags=re.I)
    text = re.sub(r"(?<=\d)\s*cr\b", " crore", text, flags=re.I)
    text = re.sub(r"(?<=\d)\s*lacs?\b", " lakh", text, flags=re.I)
    return re.sub(r"(?<=\d)\s*l\b", " lakh", text, flags=re.I)


def explicit_catalogue_scope(text: str) -> bool:
    return bool(policy_types(text.casefold()) or re.search(
        r"\b(?:life insurance|health|general insurance)\b", text, re.I,
    ))


class TextRequest(Contract):
    kind: Literal["text"] = "text"
    event_id: Identifier
    text: str = Field(min_length=1, max_length=2000, repr=False)
    selected_policy: Identifier | None = None

    def replay_input(self) -> str:
        return self.model_dump_json(
            exclude={"selected_policy"} if self.selected_policy is None else None
        )


def classify(text: str) -> Intent:
    if not text.strip() or not trusted_source_text(text):
        raise BusinessError(
            "UNSAFE_INPUT", "Use a short insurance question without private details."
        )
    for pattern, intent in PATTERNS:
        if pattern.search(text):
            return intent
    search = normalize_search(text)
    if not re.match(r"\s*(?:what is|what are|define|explain)\b",search,re.I) and (
        explicit_catalogue_scope(search) and re.search(r"\b(?:insurance|cover|coverage|family|plan|plans)\b|\d",search,re.I)
        or SEARCH_EDIT.search(search) and numerical_fragment(search)
    ):
        return Intent.POLICY_SEARCH
    if "?" in text or re.search(
        r"\b(policy|coverage|insurance|term|grace|exclusion)\b", text, re.I
    ):
        return Intent.GENERAL_ENQUIRY
    return Intent.CLARIFICATION


def authorize_recommendation(local: Intent, proposed: Recommendation | None) -> Intent:
    if local in READ_ONLY and proposed and proposed.intent in READ_ONLY:
        if local == Intent.GENERAL_ENQUIRY:
            return proposed.intent
    return local
