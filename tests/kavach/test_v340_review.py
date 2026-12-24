from secrets import token_hex

import pytest
from streamlit.testing.v1 import AppTest

from kavach.domain import BusinessError
from kavach.repository import unique_id
from kavach.review_auth import ReviewerAuth
from kavach.reviewer import ReviewerService
from test_v31_selection import send
from test_v330_rating import GOLDENS
from test_v340_underwriting import draft_version

pytest_plugins = ('test_v340_underwriting',)


def item_for(service, session, workflow):
    return next(item for item in service.queue(session)['items'] if item['proposal'] == workflow)


@pytest.mark.parametrize(('policy', 'action', 'next_state'), [
    ('IHC-PURE-101', 'approve', 'PROPOSAL_APPROVAL_PENDING'),
    ('BSL-ENDO-106', 'reject', 'PROPOSAL_INELIGIBLE'),
    ('NTL-WHOL-106', 'request_info', 'REVIEW_INFO_PENDING'),
    ('AML-ULIP-110', 'approve', 'PROPOSAL_APPROVAL_PENDING'),
    ('AML-HEAL-104', 'request_info', 'REVIEW_INFO_PENDING'),
    ('AML-CRIT-110', 'reject', 'PROPOSAL_INELIGIBLE'),
])
def test_category_reviewer_actions(lifecycle_app, policy, action, next_state):
    app = lifecycle_app
    row = next(row for row in GOLDENS if row['policy_id'] == policy)
    token, command, _ = draft_version(app, row, requires_review=True)
    assert send(app, token, command.thread_id, 'submit').component.gate['gate'] == 'REVIEW'
    key = token_hex(24)
    service = ReviewerService(app.runtime, ReviewerAuth(read_key=lambda: key), flow=app.approvals)
    try:
        session = service.auth.login(key)
        item = item_for(service, session, command.workflow_id)
        assert service.detail(session, item['id'])['category'] == row['strategy']
        event = {'review_id': item['id'], 'version': item['version'], 'round': item['round'], 'event_id': unique_id(),
                 'action': action, 'remarks': 'Confirm the coverage objective.' if action != 'approve' else ''}
        with pytest.raises(BusinessError, match='Sign in'):
            service.submit(token, event)
        first = service.submit(session, event)
        assert service.submit(session, event) == first
        assert app.controls(token, command.thread_id)['workflow']['status'] == next_state
        if action == 'request_info':
            answer = send(app, token, command.thread_id, 'review_information', {
                'review_id': item['id'], 'version': item['version'], 'round': item['round'], 'response': 'Family financial protection.',
            })
            assert answer.component.gate['gate'] == 'REVIEW'
            current = item_for(service, session, command.workflow_id)
            assert current['round'] == 2 and current['version'] == 2
            service.submit(session, event | {'review_id': current['id'], 'version': 2, 'round': 2,
                'action': 'approve', 'event_id': unique_id()})
        with app.repository.read() as db:
            assert db.execute('SELECT COUNT(*) FROM payments WHERE workflow_id=?', (command.workflow_id,)).fetchone()[0] == 0
    finally:
        service.close()


def test_reviewer_portal_shows_ulip_breakdown(lifecycle_app, monkeypatch):
    app = lifecycle_app
    row = next(row for row in GOLDENS if row['policy_id'] == 'AML-ULIP-110')
    token, command, _ = draft_version(app, row)
    assert send(app, token, command.thread_id, 'submit').component.gate['gate'] == 'REVIEW'
    key = token_hex(24)
    monkeypatch.setenv('KAVACH_RUNTIME', str(app.runtime))
    monkeypatch.setenv('KAVACH_REVIEWER_KEY', key)
    ui = AppTest.from_string('from kavach.reviewer_ui import main\nmain()').run()
    ui.text_input[0].set_value(key)
    next(button for button in ui.button if button.label == 'Sign in').click().run()
    service = ReviewerService(app.runtime, flow=app.approvals)
    selected = item_for(service, service.auth.login(key), command.workflow_id)
    ui.selectbox(key='review-selection').select(selected['id']).run()
    assert not ui.exception
    assert any('104040.00' in text.value for text in ui.text)
