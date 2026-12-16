from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
import sqlite3

import pytest

from kavach.domain import BusinessError, CustomerInput, Nominee, ProposalInput, State
from kavach.repository import BusinessRepository, owner_digest
from kavach.settings import Rates, read_config


def test_rate_config_requires_complete_nonoverlapping_ages():
    rates, rules = read_config(Path("config"))
    assert rates.per_thousand == Decimal("2")
    assert rules.payment_attempts == 3
    invalid = rates.model_dump()
    invalid["age_bands"][1]["minimum"] = 30
    with pytest.raises(ValueError, match="exactly once"):
        Rates.model_validate(invalid)


def test_leap_day_age_and_nominee_validation():
    profile = CustomerInput(
        first_name="Synthetic",
        last_name="Person",
        dob=date(2000, 2, 29),
        phone="9000000000",
        email="profile@example.test",
    )
    assert profile.age_on(date(2023, 2, 28)) == 22
    assert profile.age_on(date(2023, 3, 1)) == 23
    with pytest.raises(BusinessError, match="valid date"):
        profile.validate_dob(date(1999, 1, 1))
    proposal = ProposalInput(quote_id="q", nominees=(Nominee(name="Demo", share=75),))
    with pytest.raises(BusinessError, match="totaling 100"):
        proposal.validate_nominees()


def test_repository_ownership_and_restart(tmp_path):
    path = tmp_path / "business.db"
    repository = BusinessRepository(path)
    thread, token = repository.create_thread()
    _, intruder = repository.create_thread()
    with BusinessRepository(path).connection() as database:
        repository.require_thread(database, thread, owner_digest(token))
        with pytest.raises(BusinessError, match="unavailable"):
            repository.require_thread(database, thread, owner_digest(intruder))
        assert database.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert database.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_concurrent_workflows_and_optimistic_revision(tmp_path):
    repository = BusinessRepository(tmp_path / "business.db")
    thread, token = repository.create_thread()
    with repository.write() as database:
        database.execute("INSERT INTO products VALUES ('p', 'v', '{}')")

    def create(workflow):
        try:
            with repository.write() as database:
                database.execute(
                    "INSERT INTO workflows(id, thread_id, status, selection_id, selection_version)"
                    " VALUES (?, ?, 'ENQUIRY', 'p', 'v')",
                    (workflow, thread),
                )
        except sqlite3.IntegrityError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(create, ("w1", "w2"))) == [False, True]

    with repository.write() as database:
        workflow_id = database.execute("SELECT id FROM workflows").fetchone()[0]
        record = repository.owned_workflow(database, workflow_id, owner_digest(token))
        repository.change_state(database, record, State.ENQUIRY, State.PROFILE_PENDING)
        with pytest.raises(BusinessError, match="Reload"):
            repository.change_state(database, record, State.ENQUIRY, State.CANCELLED)
