import json

import pytest

from kavach.actions import CommandInput
from kavach.controller import Controller, command_from_view
from kavach.proposal import CategoryProposalSnapshot
from kavach.repository import unique_id
from kavach.underwriting import Outcome, compile_risk_graph
from test_proposal import NOW
from test_v31_selection import send
from test_v330_rating import GOLDENS
from test_v340_proposal import payload_for, prepare_quote


@pytest.fixture(scope='module')
def lifecycle_app(tmp_path_factory):
    controller = Controller(tmp_path_factory.mktemp('activated-lifecycle') / 'runtime', clock=lambda: NOW)
    yield controller
    controller.close()


def draft_version(app, row, **overrides):
    thread, token, quote = prepare_quote(app, row)
    payload = payload_for(row, quote) | overrides
    workflow = send(app, token, thread, 'proposal', payload).component.details
    assert workflow['status'] == 'PROPOSAL_DRAFT'
    raw = command_from_view(thread, app.controls(token, thread), unique_id())
    return token, CommandInput.model_validate(raw), quote


@pytest.mark.parametrize('row', GOLDENS, ids=[f"underwrite-{row['policy_id']}" for row in GOLDENS])
def test_all_valid_proposals_have_deterministic_decisions(lifecycle_app, row):
    app = lifecycle_app
    token, command, quote = draft_version(app, row)
    decision = app.underwriting.submit(token, command)['underwriting']
    expected = 'REFER_FOR_REVIEW' if int(row['coverage_inr']) >= 20_000_000 else 'ELIGIBLE'
    assert decision['outcome'] == expected
    assert all(rule['status'] in {'PASS', 'REFERRAL'} for rule in decision['results'])
    assert any(rule['id'] == 'UW-R02' for rule in decision['results']) == (row['strategy'] == 'pure_term')
    if row['strategy'] == 'ulip':
        assert decision['quote'] == quote
    with app.repository.read() as database:
        payload = database.execute('SELECT decision FROM underwriting WHERE workflow_id=? AND version=1', (command.workflow_id,)).fetchone()[0]
        assert json.loads(payload) == decision
        assert database.execute('SELECT COUNT(*) FROM payments WHERE workflow_id=?', (command.workflow_id,)).fetchone()[0] == 0


def test_category_failure_or_missing_wins_over_referral_and_branch_errors_fail_closed(lifecycle_app, monkeypatch):
    app = lifecycle_app
    row = next(row for row in GOLDENS if row['policy_id'] == 'AML-ULIP-110')
    token, command, _ = draft_version(app, row, declarations_confirmed=None, requires_review=True)
    assert app.underwriting.submit(token, command)['underwriting']['outcome'] == 'NEEDS_INFORMATION'
    token, command, _ = draft_version(app, row, declarations_confirmed=False, requires_review=True)
    assert app.underwriting.submit(token, command)['underwriting']['outcome'] == 'INELIGIBLE'
    with app.repository.read() as database:
        composite = database.execute('SELECT data FROM proposal_versions WHERE workflow_id=?', (command.workflow_id,)).fetchone()[0]
    proposal = CategoryProposalSnapshot.model_validate_json(composite).model_copy(update={'declarations_confirmed': True})
    product = app.enquiry.product(row['policy_id'])
    for age, result in [(17, Outcome.INELIGIBLE), (18, Outcome.REFER_FOR_REVIEW), (60, Outcome.REFER_FOR_REVIEW), (61, Outcome.INELIGIBLE)]:
        quote = proposal.quote.model_copy(update={'age': age})
        decision = app.underwriting.graph.invoke({'proposal': proposal.model_copy(update={'quote': quote}), 'quote': quote, 'product': product})['decision']
        assert decision.outcome == result

    def fail(*args):
        raise ArithmeticError('simulated branch failure')

    monkeypatch.setattr('kavach.underwriting.age_rules', fail)
    graph = compile_risk_graph(app.proposals.rates, app.proposals.rules)
    failure = graph.invoke({'proposal': proposal, 'quote': proposal.quote, 'product': product})['decision']
    assert failure.outcome == Outcome.INELIGIBLE
    assert any(rule.reason == 'BRANCH_FAILURE' for rule in failure.results)
