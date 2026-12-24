"""Convert local input to a bounded insurance query and typed filters."""

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, model_validator

from insurance_poc.providers.vector_store import Filter, Operator
from insurance_poc.rag.dataset import HEALTH, LIFE, NUMBERS, TYPE_CATEGORY

ALIASES = {
    "pure_term": ("pure term", "term life", "term policy", "term insurance", "term cover"),
    "endowment": ("endowment",),
    "whole_life": ("whole life",),
    "ulip": ("ulip", "unit linked"),
    "money_back": ("money back",),
    "health_indemnity": ("health indemnity", "indemnity health", "health insurance", "medical insurance"),
    "critical_illness": ("critical illness",),
    "personal_accident": ("personal accident",),
}
OP_WORDS = (
    r"greater than or equal to|less than or equal to|greater than|more than|less than|"
    r"at least|minimum(?: of)?|at most|maximum(?: of)?|up to|above|over|below|under|"
    r"equal to|exact(?:ly)?|around|about|approximately"
)
OP = rf"(?:((?:{OP_WORDS})\b|>=|<=|≥|≤|==|>|<|=)\s*)?"
TERM = re.compile(r"(?<![\w.,-])" + OP + r"(\d{1,3})\s*[- ]?\s*(?:years?|yrs?)\b")
AMOUNT = re.compile(
    OP + r"(cover(?:age)?(?:\s+of)?\s+|sum assured(?:\s+of)?\s+)?"
    r"(?:(inr|₹|rs\.?)[ ]*)?(\d+(?:,\d+)*(?:\.\d+)?)\s*(crores?|lakhs?|lac|lacs)?"
)
DAY_PERIODS = {
    "grace_days": r"grace(?:\s+period)?",
    "waiting_period_days": r"(?:initial\s+)?waiting(?:\s+period)?",
    "freelook_days": r"free[- ]?look(?:\s+period)?",
}
DAY_COUNT = r"(\d+)\s*-?\s*days?\b"
APPROXIMATE = {"around", "about", "approximately"}
LOWER = {"gt", "gte"}
UPPER = {"lt", "lte"}
DOMAIN = {
    "term_years": (1, 120),
    "sum_assured_inr": (1, 10**12),
    **dict.fromkeys(DAY_PERIODS, (0, 1000)),
}
LABELS = {
    "term_years": "policy duration",
    "sum_assured_inr": "coverage",
    "grace_days": "grace period",
    "freelook_days": "free-look period",
    "waiting_period_days": "waiting period",
}
Bound = tuple[Operator, int]


def _interval(field: str, bounds: list[Bound]) -> tuple[int, int]:
    low, high = DOMAIN[field]
    for op, value in bounds:
        if op in LOWER | {"eq"}:
            low = max(low, value + (op == "gt"))
        if op in UPPER | {"eq"}:
            high = min(high, value - (op == "lt"))
    return low, high


def _impossible(field: str, bounds: list[Bound]) -> bool:
    low, high = _interval(field, bounds)
    return low > high or any(
        not DOMAIN[field][0] <= value <= DOMAIN[field][1] for _, value in bounds
    )


@dataclass(frozen=True)
class NumericalIssue:
    field: str
    bounds: tuple[Bound, ...]
    reason: Literal["conflict", "ambiguity", "domain"]

    def prompt(self) -> str:
        label = LABELS[self.field]
        unit = {"term_years": "years", "sum_assured_inr": "INR"}.get(self.field, "days")
        if self.reason == "ambiguity":
            return f"Please clarify the {label} using a comparison and a value in {unit}."
        if self.reason == "domain":
            low, high = DOMAIN[self.field]
            return f"Please clarify the {label} using whole values from {low:,} to {high:,} {unit}."
        words = dict(eq="exactly", gt="greater than", gte="at least", lt="less than", lte="at most")
        conditions = " and ".join(f"{words[op]} {value:,} {unit}" for op, value in self.bounds)
        return f"Please clarify the {label}. It cannot be {conditions} at the same time."


class SearchRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    policy_type: str | None = None
    category_group: Literal["Life Insurance", "General / Health Insurance"] | None = None
    term: int | None = Field(None, gt=0, le=120)
    term_operator: Operator = "eq"
    flexible_term: bool = False
    min_coverage: int | None = Field(None, gt=0, le=10**12)
    min_coverage_operator: Literal["gt"] | None = None
    max_coverage: int | None = Field(None, gt=0, le=10**12)
    max_coverage_operator: Literal["lt"] | None = None
    insurer_code: str | None = Field(None, pattern=r"^[A-Z]{3}$")
    grace_days: int | None = Field(None, ge=0, le=1000)
    grace_days_operator: Literal["gt", "gte", "lt", "lte"] | None = None
    waiting_period_days: int | None = Field(None, ge=0, le=1000)
    waiting_period_days_operator: Literal["gt", "gte", "lt", "lte"] | None = None
    freelook_days: int | None = Field(None, ge=0, le=1000)
    freelook_days_operator: Literal["gt", "gte", "lt", "lte"] | None = None
    additional_bounds: tuple[Filter, ...] | None = None
    exclusion_id: str | None = Field(None, pattern=r"^[A-Z]{3}-[A-Z]{4}-[0-9]{3}$")

    @model_validator(mode="after")
    def coherent(self):
        if self.policy_type is not None and (
            self.policy_type not in TYPE_CATEGORY
            or TYPE_CATEGORY[self.policy_type] != self.category_group
        ):
            raise ValueError("Policy type does not match the insurance category.")
        for field in (*DAY_PERIODS, "min_coverage", "max_coverage"):
            if getattr(self, f"{field}_operator") and getattr(self, field) is None:
                raise ValueError("A comparison operator requires a numerical value.")
        if self.term is None and self.term_operator != "eq":
            raise ValueError("A term comparison requires a numerical value.")
        if self.flexible_term and (self.term is None or self.term_operator != "eq"):
            raise ValueError("Only an approximate single term can be relaxed.")
        if any(
            bound.field not in {"term_years", *DAY_PERIODS} or bound.operator not in UPPER
            for bound in self.additional_bounds or ()
        ):
            raise ValueError("Unsupported additional upper bound.")
        filters = self.filters()
        for field in NUMBERS:
            bounds = [(f.operator, f.value) for f in filters if f.field == field]
            if _impossible(field, bounds):
                raise ValueError("The request specifies contradictory numerical constraints.")
        return self

    def semantic_query(self) -> str:
        parts = [self.policy_type.replace("_", " ") if self.policy_type else "insurance policy"]
        for key, value in self.model_dump(exclude_none=True).items():
            if key not in {"policy_type", "term_operator", "flexible_term", "additional_bounds"}:
                parts.append(f"{key.replace('_', ' ')} {value}")
        if self.term_operator != "eq":
            parts.append(f"term operator {self.term_operator}")
        for bound in self.additional_bounds or ():
            parts.append(f"{bound.field.replace('_', ' ')} {bound.operator} {bound.value}")
        return " ".join(parts)

    def filters(self, tolerance: int = 0, documents=None) -> tuple[Filter, ...]:
        terms = []
        exact_coverage = (
            self.min_coverage is not None
            and self.min_coverage == self.max_coverage
            and self.min_coverage_operator is self.max_coverage_operator is None
        )
        if exact_coverage:
            terms.append(Filter(field="sum_assured_inr", value=self.min_coverage))
        for attr, field, op in (
            ("policy_type", "policy_type", "eq"),
            ("category_group", "category_group", "eq"),
            ("min_coverage", "sum_assured_inr", self.min_coverage_operator or "gte"),
            ("max_coverage", "sum_assured_inr", self.max_coverage_operator or "lte"),
            ("insurer_code", "insurer_code", "eq"),
        ):
            if exact_coverage and field == "sum_assured_inr":
                continue
            if (value := getattr(self, attr)) is not None:
                terms.append(Filter(field=field, operator=op, value=value))
        for field in DAY_PERIODS:
            if (value := getattr(self, field)) is not None:
                terms.append(
                    Filter(
                        field=field,
                        operator=getattr(self, f"{field}_operator") or "eq",
                        value=value,
                    )
                )
        if self.exclusion_id:
            document = (documents or {}).get(self.exclusion_id)
            if document is None:
                terms.append(Filter(field="doc_id", value=self.exclusion_id))
            else:
                terms.append(
                    Filter(field="sample_exclusion", value=document.metadata["sample_exclusion"])
                )
        if self.term is not None:
            if tolerance and self.flexible_term:
                terms.extend(
                    (
                        Filter(
                            field="term_years", operator="gte", value=max(1, self.term - tolerance)
                        ),
                        Filter(field="term_years", operator="lte", value=self.term + tolerance),
                    )
                )
            else:
                terms.append(
                    Filter(field="term_years", operator=self.term_operator, value=self.term)
                )
        return (*terms, *(self.additional_bounds or ()))


@dataclass(frozen=True)
class PendingClarification:
    valid: SearchRequirements
    issues: tuple[NumericalIssue, ...]

    def prompt(self) -> str:
        return " ".join(issue.prompt() for issue in self.issues)


class ClarificationNeeded(ValueError):
    def __init__(self, draft: PendingClarification):
        self.draft = draft
        super().__init__(draft.prompt())


def _operator(prefix: str | None):
    if prefix and (
        prefix.startswith(("at least", "minimum"))
        or prefix in {">=", "≥", "greater than or equal to"}
    ):
        return "gte"
    if prefix and (
        prefix.startswith(("at most", "maximum", "up to"))
        or prefix in {"<=", "≤", "less than or equal to"}
    ):
        return "lte"
    if prefix in {">", "greater than", "more than", "above", "over"}:
        return "gt"
    if prefix in {"<", "less than", "below", "under"}:
        return "lt"
    return "eq"


def _coverage(text: str, consumed: set[int]):
    bounds = []
    for match in AMOUNT.finditer(text):
        prefix, marked, currency, digits, unit = match.groups()
        marker = re.match(r"\s*(?:of\s+)?(?:cover(?:age)?|sum assured)\b", text[match.end() :])
        context = re.search(
            r"(?:cover(?:age)?|sum assured)(?:\s+(?:of|to|is|must be))?\s*$",
            text[: match.start()],
        )
        suffix = text[match.end() :]
        if re.match(r"\s*-?\s*(?:years?|yrs?|days?)\b", suffix):
            if marked or currency or unit or context:
                raise ValueError("An insurance amount must use a currency unit.")
            continue
        currency = currency or re.match(r"\s*rupees?\b", suffix)
        if not (marked or currency or unit or marker or context):
            continue
        if (
            match.end() < len(text)
            and text[match.end()].isalnum()
            and not text[match.end() - 1].isspace()
        ):
            continue
        multiplier = 10**7 if unit and unit.startswith("crore") else 10**5 if unit else 1
        amount = Decimal(digits.replace(",", "")) * multiplier
        if amount != amount.to_integral_value():
            raise ValueError("Coverage must be in whole INR.")
        amount = int(amount)
        if prefix:
            consumed.add(match.start(1))
        operator = _operator(prefix)
        if prefix in APPROXIMATE:
            bounds.extend((("gte", amount * 9 // 10), ("lte", (amount * 11 + 9) // 10)))
        else:
            bounds.append((operator if prefix else "gte", amount))
    return bounds


def _period_constraints(text: str, consumed: set[int], ambiguous: set[str]):
    for field, label in DAY_PERIODS.items():
        found = set()
        leading = rf"\b{OP}{label}\s+(?:(?:of|is|to|must be)\s+)?{OP}{DAY_COUNT}"
        for match in re.finditer(leading, text):
            first, second, days = match.groups()
            consumed.update(match.start(index) for index in (1, 2) if match[index])
            if first and second and first != second:
                ambiguous.add(field)
                continue
            found.add((first or second, int(days)))
            continuation = re.match(rf"\s+and\s+{OP}{DAY_COUNT}", text[match.end() :])
            if (
                continuation
                and continuation[1]
                and not re.match(
                    rf"\s+(?:{_PERIOD_LABELS})\b", text[match.end() + continuation.end() :]
                )
            ):
                prefix, value = continuation.groups()
                consumed.add(match.end() + continuation.start(1))
                found.add((prefix, int(value)))
        for match in re.finditer(rf"(?<![\w.,]){OP}{DAY_COUNT}\s+{label}\b", text):
            prefix, days = match.groups()
            if prefix:
                consumed.add(match.start(1))
            found.add((prefix, int(days)))
        if any(prefix in APPROXIMATE for prefix, _ in found):
            ambiguous.add(field)
        if found:
            yield field, sorted({(_operator(prefix), days) for prefix, days in found})


_PERIOD_LABELS = "|".join(DAY_PERIODS.values())
_RANGE_LABEL = rf"policy term|term|coverage|cover|sum assured|{_PERIOD_LABELS}"
_RANGE_NUM = r"(?:inr\s*|₹\s*|rs\.?\s*)?\d+(?:,\d+)*(?:\.\d+)?"
_RANGE_UNIT = r"years?|yrs?|days?|crores?|lakhs?|lacs?|rupees?"
_RANGE_OPERATOR = rf"(?:{OP_WORDS})\b|>=|<=|≥|≤|>|<"
SHORT_NUMERIC = re.compile(
    rf"^(?:please\s+)?(?:between\b|{_RANGE_OPERATOR}|(?:exactly|equal to)\b|{_RANGE_NUM})",
    re.I,
)
BOUNDARY_EDIT = re.compile(
    r"(?:change|set|replace)\s+(?:the\s+)?(minimum|maximum)\s+to\s+(.+)", re.I
)
_RANGE = re.compile(
    rf"\b(?:(?P<label>{_RANGE_LABEL})\s+)?between\s+"
    rf"(?P<first>{_RANGE_NUM})(?:\s*-?\s*(?P<first_unit>{_RANGE_UNIT})\b)?\s+and\s+"
    rf"(?P<last>{_RANGE_NUM})(?:\s*-?\s*(?P<last_unit>{_RANGE_UNIT})\b)?"
    rf"(?:\s+(?P<mode>inclusive|exclusive)\b)?(?:\s+(?P<period>{_PERIOD_LABELS})\b)?"
)
_SHARED_UNIT = re.compile(
    rf"(?:(?P<label>{_RANGE_LABEL})\s+)?(?P<first_op>{_RANGE_OPERATOR})\s*"
    rf"(?P<first>{_RANGE_NUM})\s+and\s+(?P<last_op>{_RANGE_OPERATOR})\s*"
    rf"(?P<last>{_RANGE_NUM})\s+(?P<last_unit>{_RANGE_UNIT})\b"
    rf"(?:\s+(?P<period>{_PERIOD_LABELS})\b)?"
)

_SINGLE_NUMERIC = re.compile(
    rf"(?:(?:{_RANGE_LABEL})\s+)?{OP}{_RANGE_NUM}\s*-?\s*(?:{_RANGE_UNIT})"
)


def numerical_fragment(text: str) -> bool:
    """Recognize a complete constraint, without treating an age or prose as a correction."""
    clean = re.sub(r"^(?:please|i meant)\s+", "", text.strip().casefold()).rstrip(".?!")
    return bool(
        _RANGE.fullmatch(clean)
        or _SHARED_UNIT.fullmatch(clean)
        or all(_SINGLE_NUMERIC.fullmatch(part) for part in re.split(r"\s+and\s+", clean))
    )


def _expand_range(match: re.Match) -> str:
    parts = match.groupdict()
    label = parts["label"] or parts["period"] or ""
    first_unit, last_unit = parts.get("first_unit"), parts["last_unit"]
    has_money_label = label in {"coverage", "cover", "sum assured"}
    if not first_unit and re.match(r"(?:inr|₹|rs\.?)", parts["first"]):
        first_unit = "rupees"
    if not last_unit and re.match(r"(?:inr|₹|rs\.?)", parts["last"]):
        last_unit = "rupees"
    first_unit = first_unit or last_unit or ("rupees" if has_money_label else None)
    last_unit = last_unit or first_unit
    if not first_unit or not last_unit:
        raise ValueError("Please specify the field and units for the range.")
    first_domain, last_domain = (
        "term" if unit.startswith(("year", "yr")) else "day" if unit.startswith("day") else "money"
        for unit in (first_unit, last_unit)
    )
    if first_domain != last_domain or (first_domain == "day" and not label):
        raise ValueError("Please specify one field and compatible units for the range.")
    exclusive = parts.get("mode") == "exclusive"
    lower = parts.get("first_op") or (">" if exclusive else ">=")
    upper = parts.get("last_op") or ("<" if exclusive else "<=")
    return (
        f"{label} {lower} {parts['first']} {first_unit} and "
        f"{label} {upper} {parts['last']} {last_unit}"
    ).strip()


def _canonical_bounds(bounds: list[Bound]) -> list[Bound]:
    exact = next((bound for bound in bounds if bound[0] == "eq"), None)
    if exact:
        return [exact]
    lower = [bound for bound in bounds if bound[0] in LOWER]
    upper = [bound for bound in bounds if bound[0] in UPPER]
    return ([max(lower, key=lambda b: (b[1], b[0] == "gt"))] if lower else []) + (
        [min(upper, key=lambda b: (b[1], b[0] != "lt"))] if upper else []
    )


def _clear_numeric(data: dict, field: str):
    if field == "sum_assured_inr":
        for key in (
            "min_coverage",
            "max_coverage",
            "min_coverage_operator",
            "max_coverage_operator",
        ):
            data.pop(key, None)
        return
    attr = "term" if field == "term_years" else field
    data.pop(attr, None)
    data.pop(f"{attr}_operator", None)
    if attr == "term":
        data.pop("flexible_term", None)
    data["additional_bounds"] = (
        tuple(
            bound
            for raw in data.get("additional_bounds") or ()
            if (bound := Filter.model_validate(raw)).field != field
        )
        or None
    )


def _set_numeric(data: dict, field: str, bounds: list[Bound], *, flexible=False):
    _clear_numeric(data, field)
    bounds = _canonical_bounds(bounds)
    if field == "sum_assured_inr":
        for op, amount in bounds:
            if op in LOWER | {"eq"}:
                data.update(min_coverage=amount, min_coverage_operator="gt" if op == "gt" else None)
            if op in UPPER | {"eq"}:
                data.update(max_coverage=amount, max_coverage_operator="lt" if op == "lt" else None)
        return
    attr = "term" if field == "term_years" else field
    operator, value = bounds[0]
    data[attr] = value
    data[f"{attr}_operator"] = operator if attr == "term" or operator != "eq" else None
    if attr == "term":
        data["flexible_term"] = flexible
    if len(bounds) == 2:
        upper_op, upper_value = bounds[1]
        data["additional_bounds"] = (
            *(data.get("additional_bounds") or ()),
            Filter(field=field, operator=upper_op, value=upper_value),
        )


def policy_types(text: str) -> list[str]:
    clean = re.sub(r"(?<=\w)[_-](?=[a-z])", " ", text.casefold())
    return [
        kind
        for kind, aliases in ALIASES.items()
        if any(
            re.search(rf"\b{re.escape(alias)}\b", clean)
            for alias in (kind.replace("_", " "), *aliases)
        )
    ]


def policy_selection(text: str) -> bool:
    clean = re.sub(r"(?<=\w)[_-](?=[a-z])", " ", text.strip().casefold()).rstrip(".?!")
    clean = re.sub(
        r"^(?:(?:i (?:want|prefer|meant|would like)|use|choose|select)\s+"
        r"|(?:change|set|replace)\s+(?:the\s+)?policy type\s+to\s+)",
        "",
        clean,
    )
    for kind in policy_types(clean):
        for alias in (kind.replace("_", " "), *ALIASES[kind]):
            match = re.match(rf"^{re.escape(alias)}\b(?:\s+(?:insurance|polic(?:y|ies)))?", clean)
            if match:
                rest = re.sub(r"^(?:with|for|and)\s+", "", clean[match.end() :].lstrip(" ,"))
                if not rest or numerical_fragment(rest):
                    return True
    return False


def _boundary_edit(text: str, pending: PendingClarification | None):
    if not pending or len(pending.issues) != 1:
        return text, None
    field = pending.issues[0].field
    match = BOUNDARY_EDIT.fullmatch(text)
    if not match:
        if field in DAY_PERIODS and SHORT_NUMERIC.match(text) and re.search(r"\bdays?\b", text):
            return f"{LABELS[field]} {text}", None
        if (
            field == "sum_assured_inr"
            and SHORT_NUMERIC.match(text)
            and re.search(r"\b(?:inr|rupees?|lakh|crore)\b|₹", text)
        ):
            return f"coverage {text}", None
        return text, None
    side, value = match.groups()
    if field in DAY_PERIODS:
        text = f"{LABELS[field]} {side} {value}"
    elif field == "term_years":
        text = f"term {side} {value}"
    else:
        text = f"coverage {side} {value}"
    return text, (field, LOWER if side == "minimum" else UPPER)


def _mask_ambiguous_units(text: str, ambiguous: set[str]) -> str:
    for field, label in DAY_PERIODS.items():
        invalid = (
            rf"\b{label}\s+(?:(?:of|is|to|must be)\s+)?{OP}"
            r"\d+\s*-?\s*(?:years?|yrs?)\b"
        )
        text, count = re.subn(invalid, "", text)
        if count:
            ambiguous.add(field)
    text, count = re.subn(
        rf"\b(?:policy term|term|duration)\s+{_RANGE_NUM}\s*(?:-|\bto\b)\s*"
        rf"{_RANGE_NUM}\s*(?:years?|yrs?)\b",
        "",
        text,
    )
    if count:
        ambiguous.add("term_years")
    return text


def extract_requirements(
    text: str,
    previous: SearchRequirements | None,
    docs: dict[str, Document],
    *,
    pending: PendingClarification | None = None,
) -> SearchRequirements:
    text = text.casefold().replace("_", " ").replace("–", "-")
    text, boundary_edit = _boundary_edit(text, pending)
    if pending:
        previous = pending.valid
    ambiguous = set()
    text = _mask_ambiguous_units(text, ambiguous)
    text = re.sub(r"\b(?:not|no)\s+less than(?! or equal to)\b", "at least", text)
    text = re.sub(r"\b(?:not|no)\s+(?:more|greater) than(?! or equal to)\b", "at most", text)
    if any(symbols not in {">=", "<=", "=="} for symbols in re.findall(r"[<>=≥≤]{2,}", text)):
        raise ValueError("Please specify one unambiguous numeric operator.")
    if re.search(r"[!≠~≈]\s*=?\s*\d", text):
        raise ValueError("Please specify one supported numerical operator.")
    if re.search(
        rf"\b(?:not|no|except|excluding)\s+(?:an?\s+)?(?:\d|inr\b|₹|rs\b|{OP_WORDS}|[<>])",
        text,
    ):
        raise ValueError("Please express the excluded number as a minimum, maximum or exact value.")
    text = _RANGE.sub(_expand_range, text)
    text = _SHARED_UNIT.sub(_expand_range, text)
    if re.search(rf"{_RANGE_NUM}\s*(?:-|\bto\b)\s*{_RANGE_NUM}\s*(?:{_RANGE_UNIT})\b", text):
        raise ValueError("Please use 'between' and specify the boundary inclusivity.")
    # Remove the inclusive operators before looking for an actual disjunction.
    alternatives = re.sub(r"(?:greater|less) than or equal to", "", text)
    if re.search(
        rf"\b(?:between|either|or)\s+(?:(?:{_RANGE_LABEL})\s+)?"
        rf"(?:{_RANGE_NUM}|[<>=≥≤]|{OP_WORDS})",
        alternatives,
    ):
        raise ValueError("Please specify one unambiguous numeric operator.")
    if re.search(rf"(?<!\w)-(?:\d+)(?:\.\d+)?\s*(?:{_RANGE_UNIT})\b", text):
        raise ValueError("Please specify one unambiguous numeric operator.")
    search_text = re.sub(r"(?<=\w)-(?=[a-z])", " ", text)
    matches = policy_types(search_text)
    if len(matches) > 1:
        raise ValueError("Please choose one policy type for the search.")
    kind = next(iter(matches), None)
    category = TYPE_CATEGORY.get(kind)
    if category is None:
        if re.search(r"\bhealth\b|\bgeneral insurance\b", search_text):
            category = HEALTH
        elif re.search(r"\blife insurance\b", search_text):
            category = LIFE
    data = previous.model_dump() if previous else {}
    if category and category != data.get("category_group") and pending:
        data.update(category_group=category, policy_type=None)
    elif category and category != data.get("category_group"):
        data = {"category_group": category}
    if kind:
        data["policy_type"] = kind
    term_matches = list(TERM.finditer(text))
    consumed = {match.start(1) for match in term_matches if match[1]}
    terms = [match.groups() for match in term_matches]
    numeric = {}
    issues = {issue.field: issue for issue in pending.issues} if pending else {}
    flexible = bool(terms) and all(prefix in APPROXIMATE for prefix, _ in terms)
    if terms:
        numeric["term_years"] = [(_operator(prefix), int(term)) for prefix, term in terms]
    coverage = _coverage(text, consumed)
    if not coverage and re.search(
        r"\b\d+(?:\.\d+)?\s*k\b|\b(?:minimum|maximum|exactly|around)\s+\d+\s*$", text
    ):
        raise ValueError("Please identify the unit and field for the numeric value.")
    if coverage:
        if len(coverage) == 1 and previous and data.get("min_coverage") != data.get("max_coverage"):
            incoming = coverage[0][0]
            carried = [
                (f.operator, f.value)
                for f in previous.filters()
                if f.field == "sum_assured_inr"
                and (
                    (incoming in LOWER and f.operator in UPPER)
                    or (incoming in UPPER and f.operator in LOWER)
                )
                and data.get("min_coverage" if f.operator in LOWER else "max_coverage") is not None
            ]
            if not _impossible("sum_assured_inr", coverage + carried):
                coverage += carried
        numeric["sum_assured_inr"] = coverage
    insurers = {
        (doc.metadata["insurer_code"], doc.metadata["insurer_name"].casefold())
        for doc in docs.values()
    }
    matched_insurers = {
        code
        for code, name in insurers
        if name in text or re.search(rf"\binsurer\s+{code.casefold()}\b", text)
    }
    if len(matched_insurers) > 1:
        raise ValueError("Please choose one insurer for the search.")
    if matched_insurers:
        data["insurer_code"] = matched_insurers.pop()
    numeric.update(_period_constraints(text, consumed, ambiguous))
    comparisons = re.finditer(
        rf"(?:(?:\b{OP_WORDS})\b|>=|<=|≥|≤|==|>|<|=)\s*(?={_RANGE_NUM})", text
    )
    for match in comparisons:
        if match.start() in consumed:
            continue
        fragment = re.split(r"\band\b|,", text[: match.start()])[-1]
        names = {
            "term_years": r"\b(?:term|duration)\b",
            "sum_assured_inr": r"\b(?:coverage|cover|sum assured)\b",
            **DAY_PERIODS,
        }
        named = [field for field, label in names.items() if re.search(label, fragment)]
        if not named and pending and len(issues) == 1:
            named = list(issues)
        if len(named) != 1:
            raise ValueError("Please identify the numerical field and units.")
        ambiguous.add(named[0])
    if terms and not flexible and any(prefix in APPROXIMATE for prefix, _ in terms):
        ambiguous.add("term_years")
    if flexible and len(set(numeric["term_years"])) != 1:
        ambiguous.add("term_years")
    for field, bounds in numeric.items():
        if boundary_edit and boundary_edit[0] == field:
            bounds += [bound for bound in issues[field].bounds if bound[0] not in boundary_edit[1]]
        bounds = sorted(set(bounds), key=lambda b: (b[0] in UPPER, b[0], b[1]))
        if field in ambiguous:
            continue
        if _impossible(field, bounds):
            _clear_numeric(data, field)
            outside = any(_impossible(field, [bound]) for bound in bounds)
            issues[field] = NumericalIssue(
                field, tuple(bounds), "domain" if outside else "conflict"
            )
        else:
            _set_numeric(data, field, bounds, flexible=flexible and field == "term_years")
            issues.pop(field, None)
    for field in sorted(ambiguous):
        _clear_numeric(data, field)
        issues.setdefault(field, NumericalIssue(field, (), "ambiguity"))
    if re.search(r"\bexclusions?\b", text):
        exclusions = {}
        for key, doc in sorted(docs.items()):
            wording = doc.metadata["sample_exclusion"].casefold()
            if wording in text:
                exclusions.setdefault(wording, key)
        negated = re.search(
            r"\b(?:no|without)\s+(?:any\s+|an?\s+)?exclusions?\b"
            r"|\bexclusions?\s+(?:must\s+)?(?:not|cannot)\b",
            text,
        )
        if len(exclusions) != 1 or negated:
            raise ValueError("Please specify one sample exclusion as recorded in the catalog.")
        data["exclusion_id"] = next(iter(exclusions.values()))
    valid = SearchRequirements.model_validate(data)
    if issues:
        raise ClarificationNeeded(PendingClarification(valid, tuple(issues.values())))
    return valid
