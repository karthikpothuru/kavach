import pytest
from streamlit.testing.v1 import AppTest

from kavach.repository import unique_id
from test_v31_onboarding import ask
from test_v31_selection import approve, send
from test_v330_rating import GOLDENS
from test_v340_proposal import prepare_quote

pytest_plugins = ('test_v340_underwriting',)


@pytest.mark.parametrize('policy', ['IHC-PURE-101', 'BSL-ENDO-106', 'NTL-WHOL-106', 'NTL-ULIP-109', 'AML-HEAL-104', 'AML-CRIT-110'])
def test_six_category_cards_and_independent_gates(lifecycle_app, monkeypatch, policy):
    app = lifecycle_app
    monkeypatch.setattr('kavach.ui.application', lambda *_: app)
    monkeypatch.setenv('KAVACH_RUNTIME', str(app.runtime))
    row = next(row for row in GOLDENS if row['policy_id'] == policy)
    thread, token, quote = prepare_quote(app, row)
    assert app.controls(token, thread)['can_purchase']
    ui = AppTest.from_string('from kavach.ui import main\nmain()', default_timeout=25)
    ui.session_state['thread'] = thread
    ui.session_state['token'] = token
    ui.run()
    assert not ui.exception
    key = '-' + app.controls(token, thread)['workflow']['workflow_id']
    if row['strategy'] not in {'health_indemnity', 'critical_illness'}:
        ui.text_input(key=f'nominee_0{key}').set_value('Training Nominee')
    else:
        assert not any(item.label.startswith('Nominee ') for item in ui.text_input)
    ui.radio(key=f'accuracy{key}').set_value('Yes')
    ui.radio(key=f'review{key}').set_value('No')
    ui.button(key='proposal_submit').click().run()
    assert not ui.exception
    assert app.controls(token, thread)['workflow']['status'] == 'PROPOSAL_DRAFT'
    assert send(app, token, thread, 'payment', {'mode': 'SUCCESS'}).component.kind == 'ERROR_CARD'
    assert send(app, token, thread, 'submit').component.gate['gate'] == 'G01'
    before = app.controls(token, thread)
    assert ask(app, token, thread, 'approve it').component.kind != 'APPROVAL_CARD'
    assert app.controls(token, thread)['workflow'] == before['workflow']
    for gate_code, decision in [('G01', 'approve'), ('G02', 'accept'), ('G03', 'authorize')]:
        gate = app.controls(token, thread)['gate']
        assert gate['gate'] == gate_code
        event_id = unique_id()
        assert approve(app, token, thread, gate, decision, event_id).component.kind != 'ERROR_CARD'
        assert approve(app, token, thread, gate, decision, event_id).component.kind != 'ERROR_CARD'
        assert approve(app, token, thread, gate, decision, unique_id()).component.kind == 'ERROR_CARD'
    assert app.controls(token, thread)['workflow']['status'] == 'PAYMENT_PENDING'
    with app.repository.read() as db:
        assert db.execute('SELECT COUNT(*) FROM approvals WHERE workflow_id=?', (before['workflow']['workflow_id'],)).fetchone()[0] == 3
        assert db.execute('SELECT COUNT(*) FROM payments WHERE workflow_id=?', (before['workflow']['workflow_id'],)).fetchone()[0] == 0
