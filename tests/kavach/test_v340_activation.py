import json

import pytest

from kavach.capability import CapabilityRegistry
from kavach.domain import BusinessError
from kavach.runtime_paths import runtime_path
from test_v31_onboarding import PROFILE
from test_v31_selection import send
from test_v330_rating import GOLDENS
from test_v340_payment import authorize
from test_v340_proposal import payload_for, prepare_quote

pytest_plugins = ('test_v340_underwriting',)


def test_shipped_activation_has_no_partial_or_unknown_purchase_set(lifecycle_app):
    app = lifecycle_app
    assert len(app.capabilities.records) == 60
    assert all(record.purchase_enabled for record in app.capabilities.records.values())
    rules = app.proposals.rules.lifecycle
    for invalid in [rules.purchase_policies[:-1], (*rules.purchase_policies, 'BAD-HEAL-999')]:
        with pytest.raises(ValueError, match='explicitly cover each non-native'):
            CapabilityRegistry(rules.model_copy(update={'purchase_policies': invalid}),
                               app.proposals.illustrations, app.enquiry.products)
    row = next(row for row in GOLDENS if row['policy_id'] == 'AML-HEAL-104')
    thread, token, quote = prepare_quote(app, row, family=True)
    assert not app.controls(token, thread)['can_purchase']
    assert send(app, token, thread, 'proposal', payload_for(row, quote)).component.code == 'HEALTH_INDIVIDUAL'


def test_feature_runtime_isolated_from_prior_runtime_dirs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('KAVACH_RUNTIME', raising=False)
    assert runtime_path() == tmp_path / 'runtime/v3.5'
    for prior in ('v3.1', 'v3.2', 'v3.3', 'v3.3-owner', 'v3.4'):
        with pytest.raises(BusinessError, match='isolated v3.5'):
            runtime_path(tmp_path / 'runtime' / prior)


def test_active_category_trace_does_not_expose_profiles_or_tokens(lifecycle_app):
    app = lifecycle_app
    row = next(row for row in GOLDENS if row['policy_id'] == 'AML-ULIP-110')
    token, thread, _ = authorize(app, row)
    assert send(app, token, thread, 'payment', {'mode': 'SUCCESS'}).component.details['payment_status'] == 'SUCCESS'
    policy = send(app, token, thread, 'issue').component.details['policy_id']
    app.issuance.publish(token, thread, policy)
    traces = app.trace_history(token, thread)
    body = json.dumps([event.model_dump(mode='json') for event in traces])
    assert all(secret not in body for secret in (PROFILE['email'], PROFILE['phone'], PROFILE['dob'], token, thread, policy))
    families = {event.event_type for event in traces}
    assert {'quote_rating', 'rule_result', 'approval', 'payment', 'issuance'} <= families
    assert any(event.duration_ms is not None for event in traces if event.event_type == 'quote_rating')
