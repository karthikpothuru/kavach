from pathlib import Path

import pytest

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.config import Settings
from insurance_poc.evaluation import PROFILE

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    return Settings(
        dataset={"path": ROOT / "data/synthetic_insurance_policies_manifest.csv"},
        vector_store={"provider": "faiss"},
        memory={"long_term": {"database_path": tmp_path / "test-memory.db"}},
    )


@pytest.fixture
def app(config):
    instance = initialize_application(config, offline=True)
    yield instance
    instance.close_application()


@pytest.fixture
def talk(app):
    sid = app.create_session()

    def turn(text, key=None):
        return app.process_message(Message(session_id=sid, text=text, request_id=key))

    return turn


@pytest.fixture
def onboard(talk):
    assert "Profile ready" in talk(PROFILE).text
    return talk
