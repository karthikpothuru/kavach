"""Deterministic needs extraction and owned, versioned preference memory."""

import re
from decimal import Decimal
from hashlib import sha256

from pydantic import Field

from insurance_poc.rag.dataset import TYPE_CATEGORY
from insurance_poc.rag.requirements import (
    ALIASES,
    SearchRequirements,
    extract_requirements,
    policy_types,
)
from kavach.domain import BusinessError, Contract, Frequency, Identifier
from kavach.repository import owner_digest

REQUEST = re.compile(
    r"\b(?:recommend(?:ations?)?|suggest(?:ions?)?|assess my needs|alternatives?)\b", re.I
)
PROFILE_REQUEST = re.compile(
    r"^\s*(?:please\s+)?(?:share\s+(?:a\s+)?polic(?:y|ies)\s+based\s+on\s+my\s+profile"
    r"|recommend\s+suitable\s+polic(?:y|ies)\s+for\s+me"
    r"|show\s+eligible\s+insurance\s+plans)\s*[.!?]?\s*$",
    re.I,
)
CATEGORY_SEARCH = re.compile(
    r"^\s*(?:please\s+)?(?:find|show|list|search(?:\s+for)?)\s+(?:me\s+)?"
    r"(?P<category>.+?)\s+(?:polic(?:y|ies)|plans?|options)\s*[.!?]?\s*$",
    re.I,
)


def short_category(text):
    phrase = text.strip().casefold().rstrip(".!?").replace("-", " ")
    phrase = {"term": "pure term", "health": "health insurance"}.get(phrase, phrase)
    for kind, aliases in ALIASES.items():
        if phrase in (kind.replace("_", " "), *aliases):
            return kind
    return None


OBJECTIVES = {
    "family protection": "pure term",
    "income protection": "pure term",
    "wealth creation": "ulip",
    "retirement income": "pension",
    "child education": "child",
}
BUDGET_AMOUNT = (
    r"(?P<operator>at most|up to|maximum|under|below|less than|about|around|exactly|<=|<|=)?\s*"
    r"(?:inr\s*|rs\.?\s*|₹\s*)?(?P<amount>\d(?:[\d,]*\d)?(?:\.\d{1,2})?)"
    r"(?:\s*(?P<unit>lakh[s]?|crore[s]?|k)\b)?"
)
BUDGET = re.compile(
    r"\b(?P<money_field>budget|premium)(?:\s+(?:is|of))?\s*[:=]?\s*" + BUDGET_AMOUNT,
    re.I,
)
BUDGET_PERIOD = re.compile(
    BUDGET_AMOUNT + r"(?=\s+(?:per month|per year|monthly|annually|yearly)\b)", re.I
)
FREQUENCIES = re.compile(r"\b(monthly|annual(?:ly)?|yearly|per month|per year)\b", re.I)
RIDERS = re.compile(r"\baccidental[ -]death(?: rider)?\b", re.I)
NO_BUDGET = re.compile(r"\b(?:no budget(?: limit)?|any budget|no premium limit)\b", re.I)

PREFERENCE_FRAGMENT = re.compile(
    r"\b(?:budget|premium|riders?|coverage|cover|sum assured|years?|monthly|annually?|yearly|per month|per year)\b",
    re.I,
)


class Preferences(Contract):
    requirements: SearchRequirements = Field(default_factory=SearchRequirements)
    budget: Decimal | None = Field(None, gt=0, le=1_000_000_000)
    budget_rule: str | None = None
    frequency: Frequency | None = None
    required_riders: tuple[Identifier, ...] = ()
    optional_riders: tuple[Identifier, ...] = ()
    coverage_target: int | None = None
    preliminary: bool = False
    awaiting_policy_type: bool = False

    def missing(self) -> list[str]:
        if self.budget_rule == "pending":
            return ["whether the premium is exact or a maximum"] + (
                [] if self.frequency else ["monthly or annual payments"]
            )
        if self.awaiting_policy_type:
            return ["one insurance type"]
        if self.preliminary:
            return (
                ["monthly or annual payments"]
                if self.budget is not None and not self.frequency
                else []
            )
        checks = {
            "insurance objective": not (
                self.requirements.policy_type or self.requirements.category_group
            ),
            "sum assured": self.requirements.min_coverage is None
            and self.requirements.max_coverage is None
            and self.coverage_target is None,
            "policy term": self.requirements.term is None,
            "premium budget (or no budget limit)": self.budget_rule is None,
            "monthly or annual payments": self.frequency is None,
        }
        return [question for question, missing in checks.items() if missing]


class PreferenceSnapshot(Contract):
    version: int
    customer_revision: int
    preferences: Preferences


def extract(text: str, current: Preferences, documents: dict, *, category=None) -> Preferences:
    update = {}
    normalized = text.casefold()
    for objective, product_type in OBJECTIVES.items():
        normalized = normalized.replace(objective, product_type)
    if NO_BUDGET.search(normalized):
        update.update(budget=None, budget_rule="unlimited")
    if budget := BUDGET.search(normalized) or BUDGET_PERIOD.search(normalized):
        number = budget["amount"]
        if not re.fullmatch(
            r"(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d{1,2})?", number
        ):
            raise ValueError("Use valid digit grouping in the premium amount.")
        amount = Decimal(number.replace(",", ""))
        unit = budget["unit"] or ""
        factor = (
            10**7
            if unit.startswith("crore")
            else 10**5
            if unit.startswith("lakh")
            else 1000
            if unit == "k"
            else 1
        )
        operator = budget["operator"]
        rule = {
            "about": "target",
            "around": "target",
            "under": "lt",
            "below": "lt",
            "less than": "lt",
            "<": "lt",
            "exactly": "eq",
            "=": "eq",
        }.get(operator, "lte")
        if not operator and budget.groupdict().get("money_field") == "premium":
            rule = "pending"
        update.update(budget=amount * factor, budget_rule=rule)
        normalized = normalized[: budget.start()] + " " + normalized[budget.end() :]
    if current.budget_rule == "pending" and "budget_rule" not in update:
        if re.search(r"\b(?:exact|exactly)\b", normalized):
            update["budget_rule"] = "eq"
        elif re.search(r"\b(?:at most|up to|maximum|limit)\b", normalized):
            update["budget_rule"] = "lte"
        elif re.search(r"\b(?:less than|under|below)\b", normalized):
            update["budget_rule"] = "lt"
    if frequencies := FREQUENCIES.findall(normalized):
        parsed = {
            Frequency.MONTHLY if item in {"monthly", "per month"} else Frequency.ANNUAL
            for item in frequencies
        }
        if len(parsed) != 1:
            raise ValueError("Choose one premium frequency, monthly or annual.")
        update["frequency"] = parsed.pop()
    if rider := RIDERS.search(normalized):
        prefix = re.split(r"[,.;]", normalized[: rider.start()])[-1]
        required = bool(re.search(r"\b(?:must|required|mandatory|require)\b", prefix))
        update.update(
            required_riders=("accidental-death",) if required else (),
            optional_riders=() if required else ("accidental-death",),
        )
    if re.search(r"\b(?:no riders?|without riders?)\b", normalized):
        update.update(required_riders=(), optional_riders=())
    approximate = re.search(
        r"\b(?:coverage|cover|sum assured)\s+(?:of\s+)?(?:around|about|roughly)\s+(?:inr\s*|₹\s*)?(\d[\d,]*(?:\.\d+)?)\s*(lakh[s]?|crore[s]?)?",
        normalized,
    )
    base = current.requirements
    types = policy_types(normalized) if category is None else [category]
    if len(types) > 1:
        aliases = {alias for kind in types for alias in (kind.replace("_", " "), *ALIASES[kind])}
        for alias in sorted(aliases, key=lambda item: (-len(item), item)):
            normalized = re.sub(rf"\b{re.escape(alias)}\b", " ", normalized)
        base = base.model_copy(update={"policy_type": None, "category_group": None})
        update["awaiting_policy_type"] = True
    elif types:
        kind = types[0]
        if base.policy_type and kind != base.policy_type and REQUEST.search(normalized):
            base = SearchRequirements()
            update["coverage_target"] = None
        base = base.model_copy(update={"policy_type": kind, "category_group": TYPE_CATEGORY[kind]})
        update["awaiting_policy_type"] = False
    if approximate:
        normalized = normalized[:approximate.start()] + " " + normalized[approximate.end():]
        base = base.model_copy(update={"min_coverage":None,"max_coverage":None,
            "min_coverage_operator":None,"max_coverage_operator":None})
    requirements = extract_requirements(normalized, base, documents)
    if approximate:
        unit = approximate[2] or ""
        factor = 10**7 if unit.startswith("crore") else 10**5 if unit else 1
        update["coverage_target"] = int(Decimal(approximate[1].replace(",", "")) * factor)
    elif (requirements.min_coverage, requirements.max_coverage) != (
        current.requirements.min_coverage,
        current.requirements.max_coverage,
    ):
        update["coverage_target"] = None
    update["requirements"] = requirements
    return Preferences.model_validate(current.model_dump() | update)


class NeedsAssessment:
    def __init__(self, repository, enquiry):
        self.repository = repository
        self.enquiry = enquiry

    @staticmethod
    def _snapshot(row):
        return (
            PreferenceSnapshot(
                version=row["version"],
                customer_revision=row["customer_revision"],
                preferences=Preferences.model_validate_json(row["preferences"]),
            )
            if row
            else None
        )

    def latest(self, token, thread):
        with self.repository.connection() as database:
            profile = self.repository.registered_profile(database, thread, owner_digest(token))
            if profile is None:
                return None
            return self._snapshot(
                database.execute(
                    "SELECT * FROM preference_versions WHERE thread_id=? AND customer_revision=? ORDER BY version DESC LIMIT 1",
                    (thread, profile["revision"]),
                ).fetchone()
            )

    def update(
        self, token, thread, event, *, preliminary=None, category=None, initial_requirements=None
    ):
        fingerprint = sha256(event.replay_input().encode()).hexdigest()
        with self.repository.write() as database:
            profile = self.repository.registered_profile(database, thread, owner_digest(token))
            if profile is None:
                raise BusinessError(
                    "REGISTRATION_REQUIRED", "Register or recover a synthetic profile first."
                )
            existing = database.execute(
                "SELECT * FROM preference_versions WHERE thread_id=? AND event_id=?",
                (thread, event.event_id),
            ).fetchone()
            if existing:
                if existing["request_hash"] != fingerprint:
                    raise BusinessError(
                        "EVENT_REPLAY", "This event identifier has already been used."
                    )
                if existing["customer_revision"] != profile["revision"]:
                    raise BusinessError(
                        "STALE_PROFILE", "Supply preferences for your updated profile."
                    )
                return self._snapshot(existing)
            previous = database.execute(
                "SELECT * FROM preference_versions WHERE thread_id=? ORDER BY version DESC LIMIT 1",
                (thread,),
            ).fetchone()
            snapshot = self._snapshot(previous)
            current = (
                snapshot.preferences
                if snapshot and snapshot.customer_revision == profile["revision"]
                else Preferences(requirements=initial_requirements or SearchRequirements())
            )
            try:
                if preliminary is not None:
                    current = current.model_copy(
                        update={
                            "preliminary": preliminary,
                            "awaiting_policy_type": (
                                current.awaiting_policy_type
                                and not PROFILE_REQUEST.fullmatch(event.text)
                            ),
                        }
                    )
                preferences = extract(
                    event.text, current, self.enquiry.policy_documents, category=category
                )
            except ValueError:
                raise BusinessError(
                    "NEEDS_CLARIFICATION",
                    "Clarify the preference and specify its units or comparison.",
                ) from None
            version = previous["version"] + 1 if previous else 1
            database.execute(
                "INSERT INTO preference_versions VALUES (?, ?, ?, ?, ?, ?)",
                (
                    thread,
                    version,
                    profile["revision"],
                    event.event_id,
                    fingerprint,
                    preferences.model_dump_json(),
                ),
            )
            return PreferenceSnapshot(
                version=version, customer_revision=profile["revision"], preferences=preferences
            )
