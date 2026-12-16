from pathlib import Path
from threading import Barrier, Lock

import pytest

from kavach.domain import Nominee, ProposalInput
from kavach.proposal import price_quote
from kavach.settings import read_config
from kavach.underwriting import Outcome, compile_risk_graph
from test_proposal import INPUT, NOW, PRODUCT


@pytest.mark.parametrize(
    ("age", "declared", "referral", "outcome"),
    [
        (35, True, False, Outcome.ELIGIBLE),
        (35, None, False, Outcome.NEEDS_INFORMATION),
        (35, True, True, Outcome.REFER_FOR_REVIEW),
        (60, None, True, Outcome.INELIGIBLE),
    ],
)
def test_underwriting_precedence(age, declared, referral, outcome):
    rates, rules = read_config(Path("config"))
    quote = price_quote(rates, rules, PRODUCT, INPUT, age, NOW, "q")
    proposal = ProposalInput(
        quote_id=quote.id,
        nominees=(Nominee(name="Demo", share=100),),
        declarations_confirmed=declared,
        requires_review=referral,
    )
    decision = compile_risk_graph(rates, rules).invoke(
        {"product": PRODUCT, "quote": quote, "proposal": proposal}
    )["decision"]
    assert decision.outcome == outcome
    assert {item.id for item in decision.results} == {f"UW-R{i:02}" for i in range(1, 11)}


def test_parallel_branches_reach_observation_barrier():
    rates, rules = read_config(Path("config"))
    quote = price_quote(rates, rules, PRODUCT, INPUT, 35, NOW, "q")
    proposal = ProposalInput(
        quote_id=quote.id,
        nominees=(Nominee(name="Demo", share=100),),
        declarations_confirmed=True,
        requires_review=False,
    )
    barrier = Barrier(3, timeout=3)
    events = []
    lock = Lock()

    def observe(name, stage):
        with lock:
            events.append((name, stage))
        if stage == "start":
            barrier.wait()

    decision = compile_risk_graph(rates, rules, observe).invoke(
        {"product": PRODUCT, "quote": quote, "proposal": proposal}
    )["decision"]
    assert decision.outcome == Outcome.ELIGIBLE
    assert [stage for _, stage in events] == ["start"] * 3 + ["end"] * 3
    assert len({name for name, stage in events if stage == "start"}) == 3
