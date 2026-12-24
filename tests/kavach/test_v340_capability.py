import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from kavach import repository
from kavach.capability import CapabilityRegistry
from kavach.controller import Controller
from kavach.domain import BusinessError, CategoryProposalInput, ProposalInput
from kavach.rating import ONLINE_POLICIES
from kavach.settings import LifecycleRules, read_config
from test_v31_onboarding import register
from test_v31_selection import prepare_approval


def test_all_capabilities_bound_and_only_native_enabled(tmp_path, native_only):
    app = Controller(tmp_path)
    try:
        capabilities = app.capabilities
        assert set(capabilities.records) == set(app.enquiry.products)
        assert len(capabilities.records) == 60
        assert {r.policy_id for r in capabilities.records.values() if r.purchase_enabled} == ONLINE_POLICIES
        assert all(Path(record.source_ref).is_file() for record in capabilities.records.values())
        with app.repository.read() as database:
            assert database.execute('SELECT COUNT(*) FROM lifecycle_capabilities').fetchone()[0] == 60
        capabilities.publish(app.repository)
        with pytest.raises(BusinessError, match='selected policy version'):
            capabilities.resolve('AML-ULIP-110', 'older')
        lifecycle = app.proposals.rules.lifecycle
        with pytest.raises(ValueError, match='entire verified catalogue'):
            CapabilityRegistry(lifecycle, app.proposals.illustrations, {})
        changed = lifecycle.model_copy(update={'purchase_policies': tuple(capabilities.records.keys() - ONLINE_POLICIES)})
        with pytest.raises(BusinessError, match='without a new version'):
            CapabilityRegistry(changed, app.proposals.illustrations, app.enquiry.products).publish(app.repository)
        with app.repository.read() as database:
            assert database.execute('SELECT COUNT(*) FROM lifecycle_capabilities').fetchone()[0] == 60
    finally:
        app.close()


def test_category_contract_fails_closed():
    _, rules = read_config(Path('config'))
    lifecycle = rules.lifecycle.model_dump()
    category = lifecycle['categories'][0]
    with pytest.raises(ValidationError, match='one lifecycle strategy'):
        LifecycleRules.model_validate(lifecycle | {'categories': [*lifecycle['categories'], category]})
    with pytest.raises(ValidationError, match='supported strategies'):
        LifecycleRules.model_validate(lifecycle | {'categories': [category | {'proposal': 'wrong-v1'}]})
    with pytest.raises(ValidationError, match='individual'):
        CategoryProposalInput.model_validate({'quote_id': 'q', 'nominees': [],
            'detail': {'category': 'health_indemnity', 'cover': 'family'}})
    assert ProposalInput.model_validate({'quote_id': 'q', 'nominees': []}).model_dump().get('detail') is None


def test_migrated_copy_keeps_legacy_proposal_and_failure_rolls_back(tmp_path, monkeypatch):
    app = Controller(tmp_path / 'current')
    try:
        thread, token = app.new_chat()
        register(app, token, thread)
        prepare_approval(app, token, thread)
        previous = tmp_path / 'v6.db'
        with app.repository.read() as original, closing(sqlite3.connect(previous)) as copy:
            original.backup(copy)
            copy.executescript('DROP TABLE lifecycle_capabilities; PRAGMA user_version=6;')
            expected = copy.execute('SELECT data FROM proposal_versions').fetchone()[0]
            copy.commit()
    finally:
        app.close()

    target = tmp_path / 'upgrade.db'
    with closing(sqlite3.connect(previous)) as original, closing(sqlite3.connect(target)) as copy:
        original.backup(copy)
    with monkeypatch.context() as change:
        change.setattr(repository, 'CAPABILITY_SCHEMA', repository.CAPABILITY_SCHEMA + '; invalid SQL;')
        with pytest.raises(sqlite3.OperationalError):
            repository.BusinessRepository(target)
    with closing(sqlite3.connect(target)) as db:
        assert db.execute('PRAGMA user_version').fetchone()[0] == 6
        assert db.execute("SELECT name FROM sqlite_schema WHERE name='lifecycle_capabilities'").fetchone() is None
        assert db.execute('SELECT data FROM proposal_versions').fetchone()[0] == expected

    for _ in range(2):
        migrated = repository.BusinessRepository(target)
        with migrated.read() as db:
            payload = db.execute('SELECT data FROM proposal_versions').fetchone()[0]
            assert db.execute('PRAGMA user_version').fetchone()[0] == 8
            assert db.execute('PRAGMA foreign_key_check').fetchall() == []
            assert payload == expected
            assert ProposalInput.model_validate_json(payload).nominees
