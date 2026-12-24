"""Full-catalogue ranking with a validated evidence and explanation boundary."""

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import Field, ValidationError

from insurance_poc.exceptions import ProviderError
from kavach.domain import BusinessError, Contract, CustomerInput, Product, ProductId, QuoteInput
from kavach.enquiry import Citation
from kavach.needs import Preferences
from kavach.proposal import QuoteAvailability, price_quote, quote_availability, quote_options
from kavach.rating import RateRepository, can_purchase
from kavach.domain import IllustrationInputs, IllustrativeQuoteInput
from kavach.repository import owner_digest

Reason = Literal["catalogue_match", "objective_match", "within_budget", "rider_match"]
REASONS = {
    "catalogue_match": "Meets the specified catalogue constraints.",
    "objective_match": "Matches your chosen insurance objective.",
    "within_budget": "The indicative premium fits your stated budget.",
    "rider_match": "Includes a rider you requested.",
}


class Candidate(Contract):
    product: Product
    indicative_premium: Decimal | None = None
    available_for_purchase: bool
    quote_availability: QuoteAvailability | None = None
    score: Decimal
    reasons: tuple[Reason, ...]
    rationale: Reason | None = None
    citation: Citation


class Explanation(Contract):
    product_id: ProductId
    source_id: ProductId
    reason: Reason


class GroundedOutput(Contract):
    explanations: list[Explanation] = Field(max_length=5)


class RecommendationResult(Contract):
    version: int
    products: list[Candidate]
    considered: int
    evidence_source: Literal["vector", "catalogue"]
    explanation_source: Literal["model", "deterministic"]


def ratio(actual, target):
    return Decimal(min(actual, target)) / Decimal(max(actual, target))


def within_budget(prefs, premium):
    if prefs.budget_rule not in {"lt", "lte", "eq"} or prefs.budget is None:
        return True
    if premium is None:
        return False
    return {
        "lt": premium < prefs.budget,
        "lte": premium <= prefs.budget,
        "eq": premium == prefs.budget,
    }[prefs.budget_rule]


def score(product, document, prefs, premium):
    requirements = prefs.requirements
    coverage = prefs.coverage_target or requirements.min_coverage or requirements.max_coverage
    objective = requirements.policy_type or requirements.category_group
    factors = []
    if coverage:
        factors.append((30, ratio(product.coverage, coverage)))
    if prefs.budget is not None:
        affordability = min(Decimal(1), prefs.budget / premium) if premium else Decimal(0)
        factors.append((25, affordability))
    if requirements.term:
        factors.append((20, ratio(product.term_years, requirements.term)))
    if objective:
        match = objective in {product.policy_type, document.metadata["category_group"]}
        factors.append((15, Decimal(match)))
    if prefs.optional_riders:
        matched = set(prefs.optional_riders).intersection(product.riders)
        factors.append((10, Decimal(len(matched)) / len(prefs.optional_riders)))
    return sum((value * weight for weight, value in factors), Decimal(0)) / (
        sum(weight for weight, _ in factors) or 1
    )


class Recommender:
    def __init__(self, actions, enquiry, rates, rules, model=None):
        self.actions = actions
        self.enquiry = enquiry
        self.rates = rates
        self.rules = rules
        self.model = model

    def latest(self, token, thread):
        repository = self.actions.repository
        with repository.connection() as database:
            profile = repository.registered_profile(database, thread, owner_digest(token))
            if profile is None:
                return None
            row = database.execute(
                "SELECT result FROM recommendation_results r JOIN preference_versions p "
                "ON p.thread_id=r.thread_id AND p.version=r.version "
                "WHERE p.thread_id=? AND p.customer_revision=? AND r.catalogue_version=? "
                "AND p.version=(SELECT MAX(version) FROM preference_versions WHERE thread_id=?)",
                (thread, profile["revision"], self.enquiry.version, thread),
            ).fetchone()
        return RecommendationResult.model_validate_json(row["result"]) if row else None

    def _priced(self, product: Product, prefs, age: int, now: datetime):
        if prefs.frequency is None:
            return None
        options = quote_options(self.rates, self.rules, product, age)
        if not options or prefs.frequency not in options["frequencies"]:
            return None
        if not set(prefs.required_riders) <= set(options["riders"]):
            return None
        riders = tuple(
            sorted(
                (set(prefs.optional_riders) & set(options["riders"])) | set(prefs.required_riders)
            )
        )
        try:
            if not can_purchase(product):
                if not self.rules.lifecycle or product.doc_id not in self.rules.lifecycle.purchase_policies or product.policy_type in {"health_indemnity","ulip"}:
                    return None
                request = IllustrativeQuoteInput(product_id=product.doc_id, product_version=product.version,
                    coverage=product.coverage,term_years=product.term_years,frequency=prefs.frequency,
                    riders=riders,illustration=IllustrationInputs())
                return RateRepository(self.rates,self.rules).calculate(product,request,age).installment
            quote = price_quote(
                self.rates,
                self.rules,
                product,
                QuoteInput(
                    product_id=product.doc_id,
                    product_version=product.version,
                    coverage=product.coverage,
                    term_years=product.term_years,
                    frequency=prefs.frequency,
                    riders=riders,
                ),
                age,
                now,
                "indicative",
            )
        except BusinessError:
            return None
        return quote.installment

    def _candidates(self, prefs, age, now, excluded):
        filters = prefs.requirements.filters(documents=self.enquiry.policy_documents)
        if prefs.requirements.flexible_term:
            filters = tuple(item for item in filters if item.field != "term_years")
        for product in self.enquiry.products.values():
            document = self.enquiry.policy_documents[product.doc_id]
            if product.doc_id in excluded or not all(item.matches(document) for item in filters):
                continue
            if set(prefs.required_riders).difference(product.riders):
                continue
            if product.policy_type == "pure_term" and (
                not 18 <= age <= 60 or age + product.term_years > self.rules.max_maturity_age
            ):
                continue
            premium = self._priced(product, prefs, age, now)
            budget = prefs.budget
            if not within_budget(prefs, premium) and prefs.optional_riders:
                premium = self._priced(
                    product, prefs.model_copy(update={"optional_riders": ()}), age, now
                )
            if not within_budget(prefs, premium):
                continue
            availability = quote_availability(
                self.rates,
                self.rules,
                product,
                age,
                frequency=prefs.frequency,
                required_riders=prefs.required_riders,
            )
            reasons = ["catalogue_match"]
            if prefs.requirements.policy_type or prefs.requirements.category_group:
                reasons.append("objective_match")
            if premium is not None and budget is not None and premium <= budget:
                reasons.append("within_budget")
            if set(prefs.required_riders + prefs.optional_riders).intersection(product.riders):
                reasons.append("rider_match")
            yield Candidate(
                product=product,
                indicative_premium=premium,
                available_for_purchase=availability.can_request and (can_purchase(product) or bool(self.rules.lifecycle and product.doc_id in self.rules.lifecycle.purchase_policies)),
                quote_availability=availability,
                score=score(product, document, prefs, premium),
                reasons=tuple(reasons),
                citation=Citation(doc_id=product.doc_id, uin=product.uin, insurer=product.insurer),
            )

    def _ground(self, candidates, requirements):
        if not candidates:
            return candidates, "catalogue"
        try:
            documents = self.enquiry.finder.policy_evidence(
                requirements.semantic_query(), tuple(row.product.doc_id for row in candidates)
            )
        except ProviderError:
            return candidates, "catalogue"
        evidence = {}
        for item in documents:
            evidence.setdefault(item.metadata["doc_id"], item.metadata)
        grounded = []
        for row in candidates:
            source = evidence.get(row.product.doc_id, {})
            citation = row.citation.model_copy(
                update={
                    "page_start": source.get("page_start"),
                    "page_end": source.get("page_end"),
                    "section": source.get("section_name"),
                }
            )
            grounded.append(row.model_copy(update={"citation": citation}))
        return grounded, "vector" if evidence else "catalogue"

    def _explain(self, candidates):
        if not self.model or not candidates:
            return candidates, "deterministic"
        payload = {
            "candidates": [
                {
                    "product_id": row.product.doc_id,
                    "source_id": row.citation.doc_id,
                    "reasons": row.reasons,
                }
                for row in candidates
            ]
        }
        try:
            output = GroundedOutput.model_validate(
                self.model.structured(
                    "Choose exactly one allowed reason and the supplied source ID for each candidate. Preserve order.",
                    payload,
                    GroundedOutput,
                )
            )
            if len(output.explanations) == len(candidates) and all(
                item.product_id == row.product.doc_id
                and item.source_id == row.citation.doc_id
                and item.reason in row.reasons
                for item, row in zip(output.explanations, candidates, strict=True)
            ):
                return [
                    row.model_copy(update={"rationale": item.reason})
                    for item, row in zip(output.explanations, candidates, strict=True)
                ], "model"
        except (ProviderError, ValidationError, TimeoutError):
            pass
        return candidates, "deterministic"

    def _rank(self, profile, preferences, excluded, version):
        now = self.actions.clock()
        age = CustomerInput.model_validate_json(profile["profile"]).age_on(now.date())
        candidates = list(self._candidates(preferences, age, now, excluded))
        top = sorted(candidates, key=lambda row: (-row.score, row.product.doc_id))[:5]
        top, evidence = self._ground(top, preferences.requirements)
        top, explanation = self._explain(top)
        return RecommendationResult(
            version=version,
            products=top,
            considered=len(candidates),
            evidence_source=evidence,
            explanation_source=explanation,
        )

    def preview(self, token, thread):
        repository = self.actions.repository
        with repository.read() as database:
            profile = repository.registered_profile(database, thread, owner_digest(token))
        if profile is None:
            raise BusinessError(
                "REGISTRATION_REQUIRED", "Register a profile to see eligible options."
            )
        return self._rank(profile, Preferences(preliminary=True), (), 0)

    def generate(self, token, thread, snapshot, *, alternative=False):
        repository = self.actions.repository
        owner = owner_digest(token)
        with repository.connection() as database:
            profile = repository.registered_profile(database, thread, owner)
            if not profile or profile["revision"] != snapshot.customer_revision:
                raise BusinessError("STALE_PROFILE", "Update preferences for the current profile.")
            previous = (
                database.execute(
                    "SELECT result FROM recommendation_results WHERE thread_id=? AND version<? "
                    "AND catalogue_version=? ORDER BY version DESC LIMIT 1",
                    (thread, snapshot.version, self.enquiry.version),
                ).fetchone()
                if alternative
                else None
            )
        excluded = (
            {
                row.product.doc_id
                for row in RecommendationResult.model_validate_json(previous["result"]).products
            }
            if previous
            else set()
        )
        result = self._rank(profile, snapshot.preferences, excluded, snapshot.version)
        with repository.write() as database:
            profile = repository.registered_profile(database, thread, owner)
            if not profile or profile["revision"] != snapshot.customer_revision:
                raise BusinessError("STALE_PROFILE", "Update preferences for the current profile.")
            database.execute(
                "INSERT OR IGNORE INTO recommendation_results VALUES (?, ?, ?, ?)",
                (thread, result.version, self.enquiry.version, result.model_dump_json()),
            )
            row = database.execute(
                "SELECT result,catalogue_version FROM recommendation_results WHERE thread_id=? AND version=?",
                (thread, result.version),
            ).fetchone()
            if row["catalogue_version"] != self.enquiry.version:
                raise BusinessError(
                    "STALE_CATALOGUE", "Request a recommendation for the current catalogue."
                )
        return RecommendationResult.model_validate_json(row["result"])
