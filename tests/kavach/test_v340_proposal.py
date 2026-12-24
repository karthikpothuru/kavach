import json
from pathlib import Path
import shutil

import pytest
import yaml

from kavach.controller import Controller
from kavach.rating import ONLINE_POLICIES
from test_proposal import NOW
from test_v31_onboarding import ask, register
from test_v31_selection import send
from test_v330_rating import GOLDENS, request_for


@pytest.fixture(scope='module')
def app(tmp_path_factory):
    isolated = tmp_path_factory.mktemp('category-proposals')
    config = isolated / 'config'
    config.mkdir()
    shutil.copyfile('config/kavach-premium-rates.yaml', config / 'kavach-premium-rates.yaml')
    rules = yaml.safe_load(Path('config/kavach-business-rules.yaml').read_text(encoding='utf-8'))
    rules['lifecycle'].update(version='lifecycle-staged-v1', purchase_policies=[])
    (config / 'kavach-business-rules.yaml').write_text(yaml.safe_dump(rules), encoding='utf-8')
    app = Controller(isolated / 'runtime', config=config, clock=lambda: NOW)
    yield app
    app.close()


def prepare_quote(app, row, *, family=False):
    thread, token = app.new_chat()
    register(app, token, thread)
    product = app.enquiry.product(row['policy_id'])
    ask(app, token, thread, f'Select {product.doc_id}')
    request = request_for(row, product).model_dump(mode='json')
    if product.doc_id in ONLINE_POLICIES:
        request.pop('illustration')
    elif row['strategy'] == 'health_indemnity' and not family:
        request['illustration']['health_cover'] = 'individual'
    response = send(app, token, thread, 'quote', request)
    assert response.component.kind == 'QUOTATION_CARD'
    return thread, token, response.component.details['quote']


def payload_for(row, quote):
    category = row['strategy']
    payload = {'quote_id': quote['id'], 'declarations_confirmed': True, 'requires_review': False,
               'nominees': [] if category in {'health_indemnity', 'critical_illness'} else [{'name': 'Training Nominee', 'share': '100'}]}
    if row['policy_id'] not in ONLINE_POLICIES:
        payload['detail'] = {'category': category}
        if category == 'health_indemnity':
            payload['detail']['cover'] = 'individual'
    return payload


@pytest.mark.parametrize('row', GOLDENS, ids=[f"draft-{row['policy_id']}" for row in GOLDENS])
def test_valid_preparable_proposal_for_every_policy(app, row):
    thread, token, quote = prepare_quote(app, row)
    payload = payload_for(row, quote)
    workflow = send(app, token, thread, 'proposal', payload).component.details
    assert workflow['status'] == 'PROPOSAL_DRAFT' and workflow['proposal_version'] == 1
    with app.repository.read() as database:
        data = json.loads(database.execute('SELECT data FROM proposal_versions WHERE workflow_id=?', (workflow['workflow_id'],)).fetchone()[0])
        for table in ('underwriting', 'approvals', 'payments', 'policies'):
            assert database.execute(f'SELECT COUNT(*) FROM {table} WHERE workflow_id=?', (workflow['workflow_id'],)).fetchone()[0] == 0
    if row['policy_id'] in ONLINE_POLICIES:
        assert set(data) == set(payload)
    else:
        assert data['capability']['kind'] == row['strategy'] and not data['capability']['purchase_enabled']
        assert data['quote'] == quote
        assert send(app, token, thread, 'submit').component.code == 'QUOTE_ONLY'
        if row['strategy'] == 'whole_life':
            assert data['coverage_end'] == '2091-12-16' and data['quote']['request']['term_years'] == int(row['term_years'])
        if row['strategy'] == 'ulip':
            assert data['quote']['request']['illustration']['annual_contribution'] == row['annual_contribution']


def test_mismatched_family_or_stale_proposal_remains_unwritten(app):
    health = next(row for row in GOLDENS if row['policy_id'] == 'AML-HEAL-104')
    thread, token, quote = prepare_quote(app, health, family=True)
    assert send(app, token, thread, 'proposal', payload_for(health, quote)).component.code == 'HEALTH_INDIVIDUAL'
    ulip = next(row for row in GOLDENS if row['policy_id'] == 'AML-ULIP-110')
    thread, token, quote = prepare_quote(app, ulip)
    wrong = payload_for(ulip, quote) | {'detail': {'category': 'whole_life'}}
    assert send(app, token, thread, 'proposal', wrong).component.code == 'PROPOSAL_CATEGORY'
    latest = ask(app, token, thread, 'quote annual annual contribution INR 125000').component.details['quote']
    assert latest['id'] != quote['id']
    assert send(app, token, thread, 'proposal', payload_for(ulip, quote)).component.code == 'STALE_QUOTE'
    assert app.controls(token, thread)['workflow']['proposal_version'] == 0
