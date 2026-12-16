"""Validate the supplied Phase 1A manifest without updating its bytes."""

import csv
import hashlib
import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from insurance_poc.exceptions import DatasetError
from insurance_poc.guardrails import trusted_source_text

LIFE = "Life Insurance"
HEALTH = "General / Health Insurance"
TYPE_CATEGORY = {
    "pure_term": LIFE,
    "endowment": LIFE,
    "whole_life": LIFE,
    "ulip": LIFE,
    "money_back": LIFE,
    "health_indemnity": HEALTH,
    "critical_illness": HEALTH,
    "personal_accident": HEALTH,
}
PHASE_TYPES = set(TYPE_CATEGORY) - {"money_back", "personal_accident"}
COLUMNS = (
    "doc_id",
    "insurer_name",
    "insurer_code",
    "category_group",
    "policy_type",
    "policy_type_display",
    "uin",
    "term_years",
    "sum_assured_inr",
    "grace_days",
    "freelook_days",
    "waiting_period_days",
    "sample_exclusion",
    "policy_wording_summary",
    "is_synthetic",
)
NUMBERS = {
    "term_years": 1,
    "sum_assured_inr": 1,
    "grace_days": 0,
    "freelook_days": 0,
    "waiting_period_days": 0,
}


@dataclass(frozen=True)
class Source:
    fingerprint: str
    records: tuple[dict[str, str], ...]

    @property
    def count(self) -> int:
        return len(self.records)


def read_source(path: Path) -> Source:
    try:
        raw = path.read_bytes()
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(COLUMNS)
            or set(reader.fieldnames) != set(COLUMNS)
        ):
            raise DatasetError("CSV header must contain all 15 distinct Phase 1A columns.")
        return Source(hashlib.sha256(raw).hexdigest(), tuple(reader))
    except (OSError, UnicodeError, csv.Error):
        raise DatasetError("The policy CSV could not be read.") from None


def transform(source: Source) -> list[Document]:
    docs = []
    ids: set[str] = set()
    uins: set[str] = set()
    types: Counter[str] = Counter()
    display_names: dict[str, str] = {}
    insurers: dict[str, str] = {}
    for number, row in enumerate(source.records, 2):
        try:
            doc = _document(row)
            metadata = doc.metadata
            if doc.id in ids or metadata["uin"] in uins:
                raise ValueError("duplicate document ID or UIN")
            if (
                insurers.setdefault(metadata["insurer_code"], metadata["insurer_name"])
                != (metadata["insurer_name"])
            ):
                raise ValueError("inconsistent insurer identity")
            if (
                display_names.setdefault(metadata["policy_type"], metadata["policy_type_display"])
                != (metadata["policy_type_display"])
            ):
                raise ValueError("inconsistent policy type display")
            ids.add(metadata["doc_id"])
            uins.add(metadata["uin"])
            types[metadata["policy_type"]] += 1
            docs.append(doc)
        except ValueError as error:
            raise DatasetError(f"Invalid manifest record at CSV row {number} ({error}).") from None
    if types != Counter({policy_type: 10 for policy_type in PHASE_TYPES}):
        raise DatasetError("Expected ten records for each of the six supplied Phase 1A types.")
    return docs


def _document(row: dict[str, str]) -> Document:
    if set(row) != set(COLUMNS) or any(
        not value or value != value.strip() for value in row.values()
    ):
        raise ValueError("missing, blank or malformed field")
    code = row["insurer_code"]
    if not re.fullmatch(r"[A-Z]{3}", code) or not re.fullmatch(
        rf"{code}-[A-Z]{{4}}-\d{{3}}", row["doc_id"]
    ):
        raise ValueError("invalid insurer code or document ID")
    if not re.fullmatch(rf"{code}[A-Z0-9]{{5,20}}", row["uin"]):
        raise ValueError("invalid synthetic UIN")
    policy_type = row["policy_type"]
    if TYPE_CATEGORY.get(policy_type) != row["category_group"]:
        raise ValueError("invalid policy type or inconsistent category")
    if row["is_synthetic"].lower() != "true":
        raise ValueError("record must be marked synthetic")
    if "synthetic" not in row["policy_wording_summary"].casefold():
        raise ValueError("policy wording must identify the record as synthetic")
    for field in ("insurer_name", "policy_type_display", "sample_exclusion"):
        if not any(char.isalpha() for char in row[field]):
            raise ValueError(f"invalid {field}")
    for field in (
        "insurer_name",
        "policy_type_display",
        "sample_exclusion",
        "policy_wording_summary",
    ):
        if not trusted_source_text(row[field]):
            raise ValueError(f"unsafe content in {field}")
    metadata = dict(row)
    wording = metadata.pop("policy_wording_summary")
    for field, minimum in NUMBERS.items():
        value = row[field]
        if not re.fullmatch(r"[0-9]{1,12}", value) or int(value) < minimum:
            raise ValueError(f"invalid {field}")
        metadata[field] = int(value)
    metadata["is_synthetic"] = True
    return Document(id=row["doc_id"], page_content=wording, metadata=metadata)
