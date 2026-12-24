"""Customer and reviewer labels for immutable catalogue and underwriting codes."""

import re

RIDER_NAMES = {"accidental-death": "Accidental Death Benefit"}
CATEGORY_NAMES = {
    "pure_term": "Pure term insurance",
    "endowment": "Endowment insurance",
    "whole_life": "Whole life insurance",
    "ulip": "Unit linked insurance plan (ULIP)",
    "health_indemnity": "Health indemnity insurance",
    "critical_illness": "Critical illness insurance",
}
VERSION_SUFFIX = re.compile(r"(?:^|[-_])v(\d+(?:\.\d+)*)$")
RULE_DESCRIPTIONS = {
    "UW-R01": "Entry age eligibility",
    "UW-R02": "Maximum age at policy maturity",
    "UW-R03": "Eligible product and matching coverage",
    "UW-R04": "Matching policy term with an approved premium rate",
    "UW-R05": "Nominees and total share allocation",
    "UW-R06": "Valid age from the customer profile",
    "UW-R07": "Proposal declarations and review choice",
    "UW-R08": "Riders supported by the product and rate schedule",
    "UW-R09": "Manual review flag or coverage referral threshold",
    "UW-R10": "Applicable premium rate and underwriting rule versions",
    "UW-R11": "Documented whole-life coverage end",
    "UW-R12": "Individual health configuration",
    "UW-R13": "Illustrative contribution and charges",
}
RULE_RESULTS = {
    "PASS": "Passed",
    "FAIL": "Failed",
    "MISSING": "Information needed",
    "REFERRAL": "Referred",
    "ERROR": "Check unavailable",
}
RULE_REASONS = {
    "OK": "The check passed.",
    "ENTRY_AGE": "The applicant is outside the eligible entry age range.",
    "MATURITY_AGE": "The applicant would exceed the maximum age at policy maturity.",
    "CATALOGUE_UNSUPPORTED": "The product or coverage does not match an eligible catalogue offer.",
    "TERM_UNSUPPORTED": "The policy term does not match an offer with an approved rate.",
    "NOMINEES_MISSING": "Add at least one nominee.",
    "NOMINEE_SHARES": "Nominee shares must total 100%.",
    "PROFILE_VALIDATION": "The profile does not provide a valid age.",
    "DECLARATIONS_DECLINED": "The proposal declarations must be confirmed.",
    "DECLARATIONS_MISSING": "Confirm the declarations and record the review choice.",
    "RIDER_UNSUPPORTED": "One or more riders are unavailable for this product and rate schedule.",
    "SYNTHETIC_REVIEW": "Underwriter review required",
    "RULESET_UNAVAILABLE": "The quote uses a different premium rate or underwriting rule version.",
    "BRANCH_FAILURE": "An underwriting check could not complete.",
    "COVERAGE_END_MISSING": "The documented whole-life end date is missing.",
    "INDIVIDUAL_REQUIRED": "An individual health quotation is required for this proposal.",
    "CONTRIBUTION_UNSUPPORTED": "Review the annual contribution and illustrative charges.",
    "INSURED_CONFIGURATION": "This proposal must use the insured profile without a nominee allocation.",
}


def rider_label(identifier: str) -> str:
    return RIDER_NAMES.get(identifier) or identifier.replace("-", " ").replace("_", " ").title()


def rider_labels(identifiers) -> str:
    return ", ".join(map(rider_label, identifiers)) or "None"


def version_label(identifier: str) -> str:
    if match := VERSION_SUFFIX.search(identifier):
        return f"Version {match[1]}"
    return identifier.removeprefix("synthetic-").replace("-", " ").replace("_", " ").title()


def quote_labels(quote: dict) -> str:
    if quote.get("rating"):
        return (
            f"Riders: {rider_labels(quote['request']['riders'])} | "
            f"Illustrative Rate Schedule: {quote['rate_version']}"
        )
    return (
        f"Riders: {rider_labels(quote['request']['riders'])} | "
        f"Premium Rate Schedule: {version_label(quote['rate_version'])} | "
        f"Underwriting Rules: {version_label(quote['rule_version'])}"
    )


def rule_row(identifier: str, status: str, reason: str) -> dict[str, str]:
    return {
        "Rule Description": RULE_DESCRIPTIONS.get(identifier, "Underwriting check"),
        "Result": RULE_RESULTS.get(status, "Result unavailable"),
        "Reason": RULE_REASONS.get(reason, "No further details are available for this check."),
    }
