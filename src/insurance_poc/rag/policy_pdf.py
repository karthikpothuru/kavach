"""Read and validate page-aware synthetic policy evidence."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from langchain_core.documents import Document

from insurance_poc.exceptions import DatasetError
from insurance_poc.guardrails import trusted_source_text

HEADINGS = (
    "Policy Overview",
    "Definitions",
    "Eligibility Conditions",
    "Coverage and Benefits",
    "Policy Term and Premium",
    "Grace Period and Policy Revival",
    "Waiting Period",
    "Exclusions",
    "Claim Settlement Process",
    "Free-Look and Cancellation",
    "Maturity and Termination",
    "Policy Illustrations",
)
HEADING = re.compile(r"^(\d{1,2})\. (" + "|".join(map(re.escape, HEADINGS)) + r")$")
FOOTER = "SYNTHETIC TRAINING SPECIMEN - NOT A REAL POLICY"


@dataclass(frozen=True)
class SectionText:
    number: int
    title: str
    blocks: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class PolicyPDF:
    source_file: str
    digest: str
    pages: tuple[str, ...]
    sections: tuple[SectionText, ...]


def _sections(pages: tuple[str, ...]) -> Iterator[SectionText]:
    number = 0
    blocks: dict[int, list[str]] = {}
    for page, text in enumerate(pages, 1):
        for line in text.splitlines():
            heading = HEADING.fullmatch(line)
            if heading:
                if number:
                    yield _section(number, blocks)
                number += 1
                if number > len(HEADINGS) or heading.groups() != (
                    str(number),
                    HEADINGS[number - 1],
                ):
                    raise ValueError
                blocks = {page: [line]}
            elif number:
                blocks.setdefault(page, []).append(line)
            elif line.strip():
                raise ValueError
    if number != len(HEADINGS):
        raise ValueError
    yield _section(number, blocks)


def _section(number: int, blocks: dict[int, list[str]]) -> SectionText:
    parts = tuple((page, "\n".join(lines).strip()) for page, lines in blocks.items())
    if sum(len(text) for _, text in parts) <= len(parts[0][1].splitlines()[0]):
        raise ValueError
    return SectionText(number, HEADINGS[number - 1], parts)


def load_policy_pdfs(root: Path, policies: list[Document]) -> Iterator[PolicyPDF]:
    root = root.resolve()
    expected = {f"{doc.metadata['policy_type']}/{doc.id}.pdf": doc for doc in policies}
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.suffix.casefold() == ".pdf"
    }
    if not root.is_dir() or actual != expected.keys() or len(expected) != len(policies):
        raise DatasetError("PDF mapping does not match the manifest. Check folders and filenames.")
    seen = set()
    for relative, doc in sorted(expected.items()):
        path = root / relative
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root) or resolved in seen or path.is_symlink():
                raise ValueError
            seen.add(resolved)
            yield _load_pdf(resolved, relative, doc)
        except (OSError, RuntimeError, ValueError):
            raise DatasetError(
                f"Invalid synthetic PDF for {doc.id}. Check identity, text and section structure."
            ) from None


def _load_pdf(path: Path, relative: str, doc: Document) -> PolicyPDF:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        if path.stat().st_size > 10_000_000:
            raise ValueError
        raw = path.read_bytes()
        reader = PdfReader(BytesIO(raw), strict=True)
        if reader.is_encrypted or not 1 <= len(reader.pages) <= 100:
            raise ValueError
        pages = tuple(
            _clean(page.extract_text(), doc, number) for number, page in enumerate(reader.pages, 1)
        )
        overview = " ".join(pages[0].split())
        identity = f"Policy identifier: {doc.id}. UIN: {doc.metadata['uin']}."
        if identity not in overview:
            raise ValueError
        sections = tuple(_sections(pages))
        return PolicyPDF(relative, sha256(raw).hexdigest(), pages, sections)
    except (PyPdfError, KeyError, TypeError, ArithmeticError, UnicodeError):
        raise ValueError from None


def _clean(text: str, doc: Document, page: int) -> str:
    meta = doc.metadata
    identity = f"{doc.id} | {meta['insurer_name']} | UIN {meta['uin']}"
    furniture = {FOOTER, f"{doc.id} | Page {page}", meta["policy_type_display"], identity}
    lines = [line.strip() for line in text.splitlines()]
    if lines.count(identity) != 1:
        raise ValueError
    # Remove furniture only at the page margins, leaving matching clause text intact.
    while lines and (not lines[0] or lines[0] in furniture):
        lines.pop(0)
    while lines and (not lines[-1] or lines[-1] in furniture):
        lines.pop()
    body = "\n".join(lines)
    if not body or not trusted_source_text(body):
        raise ValueError
    return body
