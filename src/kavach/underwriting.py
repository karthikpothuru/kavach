"""Parallel deterministic underwriting, evaluated against an immutable proposal version."""

import logging
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from kavach.actions import BusinessActions, CommandInput, workflow_result
from kavach.domain import BusinessError, Contract, Product, ProposalInput, State
from kavach.observability import TraceLog
from kavach.proposal import Quote, current_quote, proposal_snapshot
from kavach.settings import Rates, Rules

LOG = logging.getLogger(__name__)


class RuleStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    MISSING = "MISSING"
    REFERRAL = "REFERRAL"
    ERROR = "ERROR"


class Outcome(StrEnum):
    ELIGIBLE = "ELIGIBLE"
    INELIGIBLE = "INELIGIBLE"
    NEEDS_INFORMATION = "NEEDS_INFORMATION"
    REFER_FOR_REVIEW = "REFER_FOR_REVIEW"


class RuleResult(Contract):
    id: str
    status: RuleStatus
    reason: str
    evidence: dict[str, str | int] = {}


class Decision(Contract):
    outcome: Outcome
    ruleset: str
    results: tuple[RuleResult, ...]


class RiskFrame(TypedDict, total=False):
    product: Product
    quote: Quote
    proposal: ProposalInput
    age_results: list[RuleResult]
    product_results: list[RuleResult]
    declaration_results: list[RuleResult]
    decision: Decision
    trace_ref: tuple[str, str, str]


def check(id_: str, permitted: bool, reason: str, **evidence) -> RuleResult:
    return RuleResult(
        id=id_,
        status=RuleStatus.PASS if permitted else RuleStatus.FAIL,
        reason="OK" if permitted else reason,
        evidence=evidence,
    )


def age_rules(frame: RiskFrame, rules: Rules) -> list[RuleResult]:
    age = frame["quote"].age
    maturity = age + frame["quote"].request.term_years
    return [
        check("UW-R01", 18 <= age <= 60, "ENTRY_AGE", age=age),
        check(
            "UW-R02",
            maturity <= rules.max_maturity_age,
            "MATURITY_AGE",
            maturity_age=maturity,
            limit=rules.max_maturity_age,
        ),
        check("UW-R06", age >= 0, "PROFILE_VALIDATION"),
    ]


def product_rules(frame: RiskFrame, rates: Rates, rules: Rules) -> list[RuleResult]:
    product, quote = frame["product"], frame["quote"]
    query = quote.request
    return [
        check(
            "UW-R03",
            product.policy_type == "pure_term"
            and product.coverage == query.coverage
            and product.version == query.product_version
            and product.doc_id == query.product_id,
            "CATALOGUE_UNSUPPORTED",
            coverage=query.coverage,
        ),
        check(
            "UW-R04",
            product.term_years == query.term_years and query.term_years in rates.term_factors,
            "TERM_UNSUPPORTED",
            term=query.term_years,
        ),
        check(
            "UW-R08",
            set(query.riders) <= set(product.riders) & rates.annual_riders.keys(),
            "RIDER_UNSUPPORTED",
        ),
        check(
            "UW-R10",
            quote.rate_version == rates.version and quote.rule_version == rules.version,
            "RULESET_UNAVAILABLE",
        ),
    ]


def declaration_rules(frame: RiskFrame, rules: Rules) -> list[RuleResult]:
    proposal = frame["proposal"]
    if not proposal.nominees:
        nominees = RuleResult(id="UW-R05", status=RuleStatus.MISSING, reason="NOMINEES_MISSING")
    else:
        try:
            proposal.validate_nominees()
        except BusinessError:
            nominees = check("UW-R05", False, "NOMINEE_SHARES")
        else:
            nominees = check("UW-R05", True, "NOMINEE_SHARES")
    declarations = check("UW-R07", proposal.declarations_confirmed is True, "DECLARATIONS_DECLINED")
    if proposal.declarations_confirmed is None or proposal.requires_review is None:
        declarations = RuleResult(
            id="UW-R07", status=RuleStatus.MISSING, reason="DECLARATIONS_MISSING"
        )
    referred = (
        proposal.requires_review is True
        or frame["quote"].request.coverage >= rules.referral_coverage
    )
    referral = RuleResult(
        id="UW-R09",
        status=RuleStatus.REFERRAL if referred else RuleStatus.PASS,
        reason="SYNTHETIC_REVIEW" if referred else "OK",
    )
    return [nominees, declarations, referral]


def compile_risk_graph(
    rates: Rates,
    rules: Rules,
    observe: Callable[[str, str], None] | None = None,
    trace: TraceLog | None = None,
):
    def branch(name, evaluate):
        def operation(frame):
            start = perf_counter()
            trace_ref = frame.get("trace_ref")
            if trace and trace_ref:
                thread, correlation, workflow = trace_ref
                trace.event(
                    thread,
                    correlation,
                    "underwriting",
                    name,
                    "node_start",
                    "started",
                    workflow=workflow,
                )
            if observe:
                observe(name, "start")
            try:
                results = evaluate(frame)
            except (ValueError, KeyError, ArithmeticError, RuntimeError):
                LOG.warning("underwriting_branch_error branch=%s", name)
                results = [
                    RuleResult(id="UW-R10", status=RuleStatus.ERROR, reason="BRANCH_FAILURE")
                ]
            finally:
                if observe:
                    observe(name, "end")
                LOG.info(
                    "underwriting_branch name=%s duration_ms=%.2f",
                    name,
                    (perf_counter() - start) * 1000,
                )
            if trace and trace_ref:
                trace.event(
                    thread,
                    correlation,
                    "underwriting",
                    name,
                    "node_end",
                    "ok",
                    workflow=workflow,
                    duration=(perf_counter() - start) * 1000,
                    rule_count=len(results),
                )
            return {name: results}

        return operation

    def aggregate(frame: RiskFrame):
        results = tuple(
            frame["age_results"] + frame["product_results"] + frame["declaration_results"]
        )
        found = {item.status for item in results}
        if found & {RuleStatus.FAIL, RuleStatus.ERROR}:
            outcome = Outcome.INELIGIBLE
        elif RuleStatus.MISSING in found:
            outcome = Outcome.NEEDS_INFORMATION
        elif RuleStatus.REFERRAL in found:
            outcome = Outcome.REFER_FOR_REVIEW
        else:
            outcome = Outcome.ELIGIBLE
        return {"decision": Decision(outcome=outcome, ruleset=rules.version, results=results)}

    graph = StateGraph(RiskFrame)
    graph.add_node("fan_out", lambda _: {})
    graph.add_edge(START, "fan_out")
    branches = {
        "age_results": lambda frame: age_rules(frame, rules),
        "product_results": lambda frame: product_rules(frame, rates, rules),
        "declaration_results": lambda frame: declaration_rules(frame, rules),
    }
    for name, evaluate in branches.items():
        graph.add_node(name, branch(name, evaluate))
        graph.add_edge("fan_out", name)
    graph.add_node("fan_in", aggregate)
    graph.add_edge(list(branches), "fan_in")
    graph.add_edge("fan_in", END)
    return graph.compile()


class Underwriting:
    def __init__(
        self, actions: BusinessActions, rates: Rates, rules: Rules, *, trace: TraceLog | None = None
    ):
        self.actions = actions
        self.repository = actions.repository
        self.graph = compile_risk_graph(rates, rules, trace=trace)
        self.graph.step_timeout = rules.processing_seconds

    def submit(self, token: str, event: CommandInput) -> dict:
        def apply(database, owner):
            row = self.actions.workflow(database, event, owner)
            if event.proposal_version != row["version"] or row["status"] != State.PROPOSAL_DRAFT:
                raise BusinessError("UNDERWRITING_STATE", "Submit the current draft proposal.")
            now = self.actions.clock()
            if not row["expires_at"] or datetime.fromisoformat(row["expires_at"]) <= now:
                raise BusinessError("PROPOSAL_EXPIRED", "The current proposal has expired.")
            proposal, quote_record = proposal_snapshot(database, row)
            current_quote(database, row, quote_record["id"], owner, now)
            quote = Quote.model_validate_json(quote_record["breakdown"])
            product_row = database.execute(
                "SELECT data FROM products WHERE id=? AND version=?",
                (row["selection_id"], row["selection_version"]),
            ).fetchone()
            product = Product.model_validate_json(product_row["data"])
            self.repository.change_state(
                database, row, State.PROPOSAL_DRAFT, State.UNDERWRITING_PENDING
            )
            running = self.actions.workflow(database, event, owner, stamped=False)
            result = self.graph.invoke(
                {
                    "product": product,
                    "quote": quote,
                    "proposal": proposal,
                    "trace_ref": (event.thread_id, event.id, row["id"]),
                }
            )
            decision = result["decision"]
            state = {
                Outcome.ELIGIBLE: State.PROPOSAL_APPROVAL_PENDING,
                Outcome.INELIGIBLE: State.PROPOSAL_INELIGIBLE,
                Outcome.NEEDS_INFORMATION: State.PROPOSAL_DRAFT,
                Outcome.REFER_FOR_REVIEW: State.REVIEW_PENDING,
            }[decision.outcome]
            database.execute(
                "INSERT INTO underwriting VALUES (?, ?, ?)",
                (row["id"], row["version"], decision.model_dump_json()),
            )
            self.repository.change_state(database, running, State.UNDERWRITING_PENDING, state)
            current = self.actions.workflow(database, event, owner, stamped=False)
            return {**workflow_result(current), "underwriting": decision.model_dump(mode="json")}

        return self.actions.execute(token, event, "underwriting_submit", None, apply)
