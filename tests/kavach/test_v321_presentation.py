from kavach.presentation import quote_labels, rule_row


def test_customer_labels_preserve_catalogue_ids_and_support_later_versions():
    quote = {
        "request": {"riders": ["accidental-death"]},
        "rate_version": "synthetic-rates-v1",
        "rule_version": "synthetic-rules-v1",
    }
    assert quote_labels(quote) == (
        "Riders: Accidental Death Benefit | Premium Rate Schedule: Version 1 | "
        "Underwriting Rules: Version 1"
    )
    assert quote_labels(
        {
            "request": {"riders": ["critical-illness"]},
            "rate_version": "approved-rates-v12",
            "rule_version": "rules-v2.5",
        }
    ) == "Riders: Critical Illness | Premium Rate Schedule: Version 12 | Underwriting Rules: Version 2.5"
    assert quote["request"]["riders"] == ["accidental-death"]
    assert quote["rate_version"] == "synthetic-rates-v1"
    assert quote["rule_version"] == "synthetic-rules-v1"


def test_rule_reasons_are_readable_and_unknown_codes_have_a_safe_fallback():
    assert rule_row("UW-R01", "FAIL", "ENTRY_AGE") == {
        "Rule Description": "Entry age eligibility",
        "Result": "Failed",
        "Reason": "The applicant is outside the eligible entry age range.",
    }
    assert rule_row("UW-R09", "REFERRAL", "SYNTHETIC_REVIEW")["Reason"] == (
        "Underwriter review required"
    )
    assert rule_row("UW-R999", "UNKNOWN_STATUS", "UNKNOWN_REASON") == {
        "Rule Description": "Underwriting check",
        "Result": "Result unavailable",
        "Reason": "No further details are available for this check.",
    }
