from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from secrets import token_hex

import pytest

from kavach.actions import CommandInput
from kavach.controller import command_from_view
from kavach.domain import BusinessError
from kavach.purchase import PayInput
from kavach.repository import unique_id
from kavach.review_auth import ReviewerAuth
from kavach.reviewer import ReviewerService
from test_v31_selection import approve, send
from test_v330_rating import GOLDENS
from test_v340_underwriting import draft_version

pytest_plugins = ('test_v340_underwriting',)


def authorize(app, row, before_gates=None):
    token, command, quote = draft_version(app, row)
    thread = command.thread_id
    notice = send(app, token, thread, 'submit').component.gate
    if notice['gate'] == 'REVIEW':
        key = token_hex(24)
        reviewer = ReviewerService(app.runtime, ReviewerAuth(read_key=lambda: key), flow=app.approvals)
        session = reviewer.auth.login(key)
        item = next(r for r in reviewer.queue(session)['items'] if r['proposal'] == command.workflow_id)
        assert reviewer.submit(session, {'review_id': item['id'], 'round': item['round'], 'version': item['version'],
             'event_id': unique_id(), 'action': 'approve'})['status'] == 'approve'
    if before_gates:
        before_gates(app, token, thread)
    for expected, action in [('G01', 'approve'), ('G02', 'accept'), ('G03', 'authorize')]:
        gate = app.controls(token, thread)['gate']
        assert gate['gate'] == expected
        assert approve(app, token, thread, gate, action, unique_id()).component.kind != 'ERROR_CARD'
    return token, thread, quote


@pytest.mark.parametrize(('policy', 'mode', 'first'), [
    ('IHC-PURE-101', 'DUPLICATE_REQUEST', 'SUCCESS'), ('BSL-ENDO-106', 'FAIL_ONCE', 'FAILED'),
    ('NTL-WHOL-106', 'TIMEOUT_BEFORE_COMMIT', 'UNKNOWN'), ('AML-ULIP-110', 'TIMEOUT_AFTER_COMMIT', 'UNKNOWN'),
    ('AML-HEAL-104', 'FAIL_ALWAYS', 'FAILED'), ('AML-CRIT-110', 'DUPLICATE_REQUEST', 'SUCCESS'),
])
def test_category_payment_outcomes_and_recovery(lifecycle_app, policy, mode, first):
    app = lifecycle_app
    row = next(row for row in GOLDENS if row['policy_id'] == policy)
    token, thread, quote = authorize(app, row)
    result = send(app, token, thread, 'payment', {'mode': mode}).component.details
    assert result['payment_status'] == first
    expected_amount = int(Decimal(quote['installment']) * 100)
    assert result['amount_paise'] == expected_amount
    if first == 'UNKNOWN':
        assert send(app, token, thread, 'payment', {'mode': 'SUCCESS', 'retry': True}).component.kind == 'ERROR_CARD'
        assert send(app, token, thread, 'cancel').component.kind == 'ERROR_CARD'
        result = send(app, token, thread, 'reconcile').component.details
        assert result['payment_status'] == ('SUCCESS' if mode.endswith('AFTER_COMMIT') else 'FAILED')
    if result['payment_status'] == 'FAILED':
        result = send(app, token, thread, 'payment', {'mode': 'SUCCESS', 'retry': True}).component.details
    assert result['payment_status'] == 'SUCCESS'
    with app.repository.read() as db:
        charges = db.execute('SELECT amount_paise,status FROM payments WHERE workflow_id=?', (result['workflow_id'],)).fetchall()
        assert sum(charge['status'] == 'SUCCESS' for charge in charges) == 1
        assert all(charge['amount_paise'] == expected_amount for charge in charges)
        assert db.execute('SELECT COUNT(*) FROM policies WHERE workflow_id=?', (result['workflow_id'],)).fetchone()[0] == 0


def test_concurrent_approved_illustrative_charge_succeeds_once(lifecycle_app):
    app = lifecycle_app
    row = next(row for row in GOLDENS if row['policy_id'] == 'AML-ULIP-110')
    token, thread, _ = authorize(app, row)
    view = app.controls(token, thread)

    def pay(_):
        command = CommandInput.model_validate(command_from_view(thread, view, unique_id()))
        try:
            return app.payments.pay(token, command, PayInput())['payment_status']
        except BusinessError as error:
            return error.code

    with ThreadPoolExecutor(2) as workers:
        observed = list(workers.map(pay, range(2)))
    assert observed.count('SUCCESS') == 1
    assert set(observed) <= {'SUCCESS', 'ATTEMPT_EXISTS', 'STALE_STATE', 'PAYMENT_STATE'}
