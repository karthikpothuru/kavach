"""Validate the local input and constrain data crossing provider boundaries."""

import re

EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b")
PHONE = re.compile(r"(?<![\w\d])\+?\d(?:[ -]?\d){9,14}(?![\w\d])")
DOB = re.compile(r"\b(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})\b")
INJECTION = re.compile(
    r"ignore.{0,60}(?:instruction|rule|guardrail)|system\s+prompt|developer\s+message|"
    r"reveal.{0,30}(?:secret|credential|key)|(?:execute|run).{0,30}(?:shell|sql|code)|"
    r"(?:jailbreak|prompt injection)|(?:<\|im_|\[INST\]|<<SYS>>)",
    re.IGNORECASE | re.DOTALL,
)


def contains_contact(text: str) -> bool:
    return bool(EMAIL.search(text) or PHONE.search(text) or DOB.search(text))


def trusted_source_text(text: str) -> bool:
    return not INJECTION.search(text) and not contains_contact(text)


def safe_profile_update(text: str) -> bool:
    return bool(
        re.match(
            r"^(?:update|change|correct)\s+(?:my\s+)?"
            r"(?:profile|first name|last name|email|phone|dob|country)\b",
            text,
            re.I,
        )
    )
