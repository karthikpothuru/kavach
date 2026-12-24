"""Audit catalogue pricing using the same deterministic code as the quote service."""

from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path

from kavach.controller import provider_settings
from kavach.domain import BusinessError, QuoteInput
from kavach.enquiry import Enquiry
from kavach.proposal import price_quote, quote_options
from kavach.settings import read_config


def audit(products, rates, rules):
    now = datetime.now(timezone.utc)
    rows = []
    active_terms = set()
    active_riders = set()
    errors = []
    for product in sorted(products, key=lambda item: item.doc_id):
        ages = []
        checked = 0
        blocked_by_maturity = 0
        unrated_riders = []
        for age in range(18, 61):
            options = quote_options(rates, rules, product, age)
            if not options:
                if (
                    product.policy_type == "pure_term"
                    and age + product.term_years > rules.max_maturity_age
                ):
                    blocked_by_maturity += 1
                continue
            ages.append(age)
            active_terms.add(product.term_years)
            active_riders.update(options["riders"])
            unrated_riders = sorted(set(product.riders) - rates.annual_riders.keys())
            for frequency in options["frequencies"]:
                for count in range(min(4, len(options["riders"])) + 1):
                    for riders in combinations(options["riders"], count):
                        request = QuoteInput(
                            product_id=product.doc_id,
                            product_version=product.version,
                            coverage=product.coverage,
                            term_years=product.term_years,
                            frequency=frequency,
                            riders=riders,
                        )
                        try:
                            price_quote(rates, rules, product, request, age, now, "catalogue-audit")
                            checked += 1
                        except BusinessError as error:
                            errors.append(
                                {
                                    "product_id": product.doc_id,
                                    "age": age,
                                    "frequency": frequency,
                                    "riders": riders,
                                    "code": error.code,
                                }
                            )
        if unrated_riders:
            errors.append(
                {
                    "product_id": product.doc_id,
                    "riders": unrated_riders,
                    "code": "UNRATED_CATALOGUE_RIDERS",
                }
            )
        reason = (
            None
            if ages
            else (
                "PRODUCT_TYPE_ENQUIRY_ONLY"
                if product.policy_type != "pure_term"
                else "NO_APPROVED_TERM_FACTOR"
                if product.term_years not in rates.term_factors
                else "NO_ELIGIBLE_AGES"
            )
        )
        rows.append(
            {
                "product_id": product.doc_id,
                "policy_type": product.policy_type,
                "term_years": product.term_years,
                "coverage_inr": product.coverage,
                "quote_ages": ages,
                "enquiry_only_reason": reason,
                "maturity_exclusions": blocked_by_maturity,
                "frequencies": ["annual", "monthly"] if ages else [],
                "riders": sorted(set(product.riders) & rates.annual_riders.keys()) if ages else [],
                "unrated_catalogue_riders": unrated_riders,
                "verified_combinations": checked,
            }
        )
    return {
        "rate_version": rates.version,
        "rule_version": rules.version,
        "catalogue_products": len(rows),
        "quotable_products": sum(bool(row["quote_ages"]) for row in rows),
        "verified_combinations": sum(row["verified_combinations"] for row in rows),
        "unused_approved_term_factors": sorted(rates.term_factors.keys() - active_terms),
        "unused_approved_rider_rates": sorted(rates.annual_riders.keys() - active_riders),
        "mapping_errors": errors,
        "products": rows,
    }


def main():
    rates, rules = read_config(Path("config"))
    enquiry = Enquiry(provider_settings(None), offline=True)
    try:
        result = audit(enquiry.products.values(), rates, rules)
        print(json.dumps(result, indent=2))
        return int(bool(result["mapping_errors"]))
    finally:
        enquiry.close()


if __name__ == "__main__":
    raise SystemExit(main())
