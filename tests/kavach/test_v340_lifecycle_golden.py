"""Executable, dataset-driven lifecycle oracles on the shipped configuration."""

from decimal import Decimal
from secrets import token_hex

import pytest

from kavach.domain import BusinessError
from kavach.rating import ONLINE_POLICIES
from kavach.repository import unique_id
from kavach.review_auth import ReviewerAuth
from kavach.reviewer import ReviewerService
from test_v31_onboarding import ask
from test_v31_selection import approve, send
from test_v330_rating import GOLDENS, csv_rows, request_for
from test_v340_payment import authorize
from test_v340_proposal import payload_for, prepare_quote

pytest_plugins = ('test_v340_underwriting',)

CASES = csv_rows('evals/kavach_v340_lifecycle_cases.csv')
QUOTE_CASES = {row['policy_id']: row for row in GOLDENS}


def check_quote(case, quote):
    assert quote['rate_version'] == case['rate_version']
    assert int(Decimal(quote['installment']) * 100) == int(case['monthly_paise'])
    for field in ('coverage', 'term_years'):
        assert int(quote['request'][field]) == int(case['coverage_inr' if field == 'coverage' else field])


def check_ledger(app, workflow, case):
    with app.repository.read() as db:
        predicates = {'approval_rows': 'FROM approvals WHERE workflow_id=?',
                      'successful_payments': "FROM payments WHERE workflow_id=? AND status='SUCCESS'",
                      'policy_rows': 'FROM policies WHERE workflow_id=?',
                      'certificate_rows': 'FROM certificates c JOIN policies p ON p.id=c.policy_id WHERE p.workflow_id=?'}
        for field, query in predicates.items():
            assert db.execute(f'SELECT COUNT(*) {query}', (workflow,)).fetchone()[0] == int(case[field])


def review(app, token, thread, workflow, action):
    assert send(app, token, thread, 'submit').component.gate['gate'] == 'REVIEW'
    current = app.review_status(token, thread)
    ask(app, token, thread, 'Approve the referral')
    assert app.review_status(token, thread) == current
    key = token_hex(24)
    service = ReviewerService(app.runtime, ReviewerAuth(read_key=lambda: key), flow=app.approvals)
    session = service.auth.login(key)
    item = next(item for item in service.queue(session)['items'] if item['proposal'] == workflow)
    raw = {'review_id': item['id'], 'round': item['round'], 'version': item['version'],
           'event_id': unique_id(), 'action': action, 'remarks': 'Please confirm the synthetic cover objective.'}
    assert service.submit(session, raw)['status'] == action
    with pytest.raises(BusinessError, match='Reload'):
        service.submit(session, raw | {'event_id': unique_id()})
    if action == 'request_info':
        reply = send(app, token, thread, 'review_information', {
            'review_id': item['id'], 'round': item['round'], 'version': item['version'],
            'response': 'Family income protection.',
        })
        assert reply.component.gate['gate'] == 'REVIEW'
        assert app.controls(token, thread)['workflow']['proposal_version'] == item['version'] + 1


def complete_success(app, token, thread, case):
    state = app.controls(token, thread)['workflow']
    assert send(app, token, thread, 'issue').component.kind == 'ERROR_CARD'
    mode = case['mock_mode'] or 'SUCCESS'
    attempt = send(app, token, thread, 'payment', {'mode': mode}).component.details
    assert attempt['amount_paise'] == int(case['monthly_paise'])
    if mode != 'SUCCESS':
        assert attempt['payment_status'] == 'UNKNOWN'
        assert send(app, token, thread, 'payment', {'mode': 'SUCCESS', 'retry': True}).component.kind == 'ERROR_CARD'
        settled = send(app, token, thread, 'reconcile').component.details
        if mode == 'TIMEOUT_BEFORE_COMMIT':
            assert settled['payment_status'] == 'FAILED'
            settled = send(app, token, thread, 'payment', {'mode': 'SUCCESS', 'retry': True}).component.details
        assert settled['payment_status'] == 'SUCCESS'
        return
    policy = send(app, token, thread, 'issue').component.details['policy_id']
    app.issuance.publish(token, thread, policy)
    result = app.issuance.service(token, thread, policy)
    assert result['product']['doc_id'] == case['policy_id'] and result['certificate_ready']
    if case['scenario'] == 'CERT_SERVICE':
        first = app.issuance.certificate(token, thread, policy)
        app.issuance._path(policy).unlink()
        app.issuance.publish(token, thread, policy)
        assert app.issuance.certificate(token, thread, policy) == first
        other_thread, other_token = app.new_chat()
        with pytest.raises(BusinessError):
            app.issuance.service(other_token, other_thread, policy)
        assert app.issuance.words(token, thread, policy, 'What is the sample exclusion?')['product_version'] == state['product_version']


def assert_out_of_order_denied(app, token, thread):
    current = app.controls(token, thread)
    assert current['gate']['gate'] == 'G01'
    forged = current['gate'] | {'gate': 'G03'}
    assert approve(app, token, thread, forged, 'authorize', unique_id()).component.kind == 'ERROR_CARD'
    assert send(app, token, thread, 'payment', {'mode': 'SUCCESS'}).component.kind == 'ERROR_CARD'
    assert app.controls(token, thread)['workflow'] == current['workflow']


@pytest.mark.parametrize('case', CASES, ids=[row['case_id'] for row in CASES])
def test_lifecycle_case(lifecycle_app, case):
    app = lifecycle_app
    row = QUOTE_CASES[case['policy_id']]
    scenario = case['scenario']
    if scenario in {'HAPPY', 'GATES', 'PAY_RECOVERY', 'CERT_SERVICE'}:
        token, thread, quote = authorize(app, row, assert_out_of_order_denied if scenario == 'GATES' else None)
        if scenario == 'GATES':
            workflow = app.controls(token, thread)['workflow']
            with app.repository.read() as db:
                approvals = db.execute('SELECT gate, action, interrupt_id FROM approvals WHERE workflow_id=?', (workflow['workflow_id'],)).fetchall()
                assert len({entry['interrupt_id'] for entry in approvals}) == len(approvals)
                assert {'G01', 'G02', 'G03'} <= {entry['gate'] for entry in approvals}
            assert ask(app, token, thread, 'Pay now').component.kind != 'PAYMENT_RESULT'
        else:
            complete_success(app, token, thread, case)
    else:
        thread, token, quote = prepare_quote(app, row)
        payload = payload_for(row, quote)
        if scenario == 'BAD_INPUT':
            if row['policy_id'] in ONLINE_POLICIES:
                payload['nominees'][0]['share'] = '99.99'
                assert send(app, token, thread, 'proposal', payload).component.code == 'INVALID_NOMINEES'
            else:
                payload['detail'] = {'category': 'ulip' if row['strategy'] != 'ulip' else 'whole_life'}
                assert send(app, token, thread, 'proposal', payload).component.code == 'PROPOSAL_CATEGORY'
        else:
            if scenario == 'HARD_FAIL':
                product = app.enquiry.product(row['policy_id'])
                bad_quote = request_for(row, product).model_dump(mode='json')
                if row['policy_id'] in ONLINE_POLICIES:
                    bad_quote.pop('illustration')
                bad_quote['coverage'] += 1
                assert send(app, token, thread, 'quote', bad_quote).component.kind == 'ERROR_CARD'
                payload |= {'declarations_confirmed': False, 'requires_review': True}
            elif scenario == 'NEED_INFO':
                payload |= {'declarations_confirmed': None, 'requires_review': True}
            else:
                payload |= {'requires_review': True}
            workflow = send(app, token, thread, 'proposal', payload).component.details
            if scenario == 'REVIEW':
                review(app, token, thread, workflow['workflow_id'], case['review_action'])
            else:
                result = send(app, token, thread, 'submit').component.details['underwriting']
                assert result['outcome'] == ('INELIGIBLE' if scenario == 'HARD_FAIL' else 'NEEDS_INFORMATION')
                assert any(rule['id'] == 'UW-R07' and rule['status'] != 'PASS' for rule in result['results'])
                assert not app.controls(token, thread).get('gate')
                if scenario == 'NEED_INFO':
                    repeated = send(app, token, thread, 'submit').component.details
                    assert repeated['proposal_version'] == workflow['proposal_version']
                    assert repeated['underwriting'] == result
    check_quote(case, quote)
    view = app.controls(token, thread)
    assert view['workflow']['status'] == case['expected_state']
    check_ledger(app, view['workflow']['workflow_id'], case)
