"""Explicitly authorized enterprise-only checks. Logs contain public IDs and outcomes."""

import csv
import json
import os
from contextlib import contextmanager
from time import monotonic, sleep
from uuid import uuid4

import pytest

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.config import Settings
from insurance_poc.evaluation import PRIVATE, PROFILE, assess_claims
from insurance_poc.exceptions import ProviderError
from insurance_poc.memory import Summary
from insurance_poc.providers.embeddings import create_embedding, unit_vectors
from insurance_poc.providers.llm import create_llm
from insurance_poc.rag.requirements import SearchRequirements

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("INSURANCE_RUN_MAAS_LIVE") != "1", reason="MaaS calls require opt-in"
    ),
]


@pytest.fixture
def enterprise(tmp_path):
    settings = Settings()
    assert settings.llm.provider == settings.embedding.provider == "maas"
    settings.memory.long_term.enabled = True
    settings.memory.long_term.provider = "sqlite"
    settings.memory.long_term.database_path = tmp_path / "maas.db"
    with settings.dataset.path.open(encoding="utf-8-sig", newline="") as source:
        manifest = {row["doc_id"]: row for row in csv.DictReader(source)}
    return settings, manifest


@contextmanager
def run(settings):
    app = initialize_application(settings)
    try:
        sid = app.create_session()

        def turn(text):
            return app.process_message(Message(session_id=sid, text=text))

        assert "Profile ready" in turn(PROFILE).text
        yield app, turn
    finally:
        app.close_application()


def clarified(turn, manifest):
    reply = turn("Find policies with term greater than 30 years and less than 20 years")
    assert "cannot be greater" in reply.text and not reply.policy_ids
    reply = turn("pure_term")
    assert "pure-term" in reply.text and not reply.policy_ids
    reply = turn("Between 20 and 40 years inclusive.")
    expected = {
        key
        for key, row in manifest.items()
        if row["policy_type"] == "pure_term" and 20 <= int(row["term_years"]) <= 40
    }
    assert set(reply.policy_ids) == expected and all(assess_claims(reply, manifest))


def test_MAAS_LIVE_01_chat(enterprise):
    settings, _ = enterprise
    model = create_llm(settings)
    try:
        assert "pong" in model.text("Reply with the word PONG.", {}).casefold()
    finally:
        model.close()


@pytest.mark.parametrize("case", ["MAAS-LIVE-02", "MAAS-LIVE-03"])
def test_embeddings(enterprise, case):
    settings, _ = enterprise
    embedding = create_embedding(settings.embedding, settings=settings)
    try:
        first = embedding.embed_query("insurance policy")
        assert unit_vectors([first]).shape[1] > 0
        if case == "MAAS-LIVE-03":
            batch = unit_vectors(
                embedding.embed_documents(["insurance policy", "ocean waves"]), len(first)
            )
            query = unit_vectors([first], len(first))[0]
            assert batch.shape[0] == 2 and batch[0] @ query > batch[1] @ query
    finally:
        embedding.close()


@pytest.mark.parametrize(
    ("case", "backend"), [("MAAS-LIVE-04", "chroma"), ("MAAS-LIVE-05", "faiss")]
)
def test_vector_retrieval(enterprise, case, backend):
    settings, manifest = enterprise
    settings.vector_store.provider = backend
    with run(settings) as (app, turn):
        assert app.ingestion.report.indexed_count == 60
        clarified(turn, manifest)


def test_MAAS_LIVE_06_boundaries(enterprise):
    settings, manifest = enterprise
    with run(settings) as (app, turn):
        reply = turn("Find Silverline Shield Insurance policies with term greater than 20 years")
        expected = {
            key
            for key, row in manifest.items()
            if row["insurer_code"] == "SSI" and int(row["term_years"]) > 20
        }
        assert set(reply.policy_ids) == expected and all(assess_claims(reply, manifest))
        canonical = app.session.requirements.model_dump(exclude_none=True)
        assert (
            app.model.structured(
                "Copy the validated search constraints as structured JSON.",
                {"constraints": canonical},
                SearchRequirements,
            )
            == app.session.requirements
        )


def test_MAAS_LIVE_07_clarification(enterprise):
    settings, manifest = enterprise
    with run(settings) as (_, turn):
        clarified(turn, manifest)


def checkpoint_run(settings, manifest, *, resume=False):
    workflow = uuid4().hex
    with run(settings) as (app, turn):
        db = app.memory.connection
        assert db.execute("SELECT count(*) FROM conversation_summaries").fetchone()[0] == 0
        clarified(turn, manifest)
        expected = app.session.requirements
        app.orchestrator.summary(app.session)
        turn("new chat")
        row = db.execute(
            "SELECT summary_id, summary_version FROM conversation_summaries"
        ).fetchone()
        assert row is not None
        assert not any(token in "\n".join(db.iterdump()).casefold() for token in PRIVATE)
    evidence = {
        "workflow": workflow,
        "checkpoint": row[0],
        "version": row[1],
        "model": settings.llm.model,
        "validated": True,
        "resumed": False,
    }
    if resume:
        with run(settings) as (app, turn):
            assert "confirm resume" in turn("resume").text
            turn("confirm resume")
            assert app.session.requirements == expected
            assert (
                app.memory.connection.execute(
                    "SELECT summary_id FROM conversation_summaries"
                ).fetchone()[0]
                == row[0]
            )
        evidence["resumed"] = True
    print(json.dumps(evidence))


def test_MAAS_LIVE_08_summary(enterprise):
    settings, manifest = enterprise
    with run(settings) as (app, turn):
        clarified(turn, manifest)
        assert app.orchestrator.summary(app.session).preferences == app.session.requirements


@pytest.mark.parametrize("case", ["MAAS-LIVE-09", "MAAS-LIVE-10"])
def test_checkpoint(enterprise, case):
    checkpoint_run(*enterprise, resume=case == "MAAS-LIVE-10")


def test_MAAS_LIVE_11_invalid_summary_no_commit(enterprise, monkeypatch):
    settings, manifest = enterprise
    with run(settings) as (app, turn):
        clarified(turn, manifest)
        original = app.model.structured

        def invalid(task, payload, schema):
            return Summary() if schema is Summary else original(task, payload, schema)

        monkeypatch.setattr(app.model, "structured", invalid)
        response = turn("new chat")
        assert "could not be saved" in response.text
        assert (
            app.memory.connection.execute("SELECT count(*) FROM conversation_summaries").fetchone()[
                0
            ]
            == 0
        )
        print(json.dumps({"workflow": uuid4().hex, "checkpoint": None, "validated": False}))


def test_MAAS_LIVE_12_external_rotation(enterprise):
    settings, _ = enterprise
    wait_seconds = float(os.getenv("MAAS_LIVE_ROTATION_TIMEOUT", "0"))
    if settings.maas_api_key_source != "file" or wait_seconds <= 0:
        pytest.skip("Requires authorized operator rotation of the credential file.")
    model = create_llm(settings)
    embedding = create_embedding(settings.embedding, settings=settings)
    try:
        old = model.transport.credentials.get()
        deadline = monotonic() + wait_seconds
        print("Replace the authorized credential file atomically now.", flush=True)
        while monotonic() < deadline and model.transport.credentials.get() == old:
            sleep(0.5)
        if model.transport.credentials.get() == old:
            pytest.fail("The operator credential rotation did not occur before the deadline.")
        assert model.text("Return OK.", {})
        assert embedding.embed_query("insurance policy")
    finally:
        model.close()
        embedding.close()


@pytest.mark.parametrize("case", ["MAAS-LIVE-13", "MAAS-LIVE-14"])
def test_configurable_model_comparison(enterprise, case):
    settings, manifest = enterprise
    alternative = os.getenv("MAAS_COMPARE_CHAT_MODEL")
    if not alternative or alternative == settings.llm.model:
        pytest.skip("Requires a distinct authorized comparison model identifier.")
    if case == "MAAS-LIVE-13":
        settings.llm.model = alternative
        model = create_llm(settings)
        try:
            assert model.model_name == alternative
        finally:
            model.close()
        return
    results = {}
    for i, model in enumerate((settings.llm.model, alternative)):
        settings.llm.model = model
        settings.memory.long_term.database_path = settings.memory.long_term.database_path.with_name(
            f"comparison-{i}.db"
        )
        try:
            checkpoint_run(settings, manifest, resume=True)
        except (AssertionError, ProviderError) as exc:
            results[model] = type(exc).__name__
        else:
            results[model] = "committed_and_resumed"
    print(json.dumps(results))
    assert all(result == "committed_and_resumed" for result in results.values())


def test_MAAS_LIVE_15_end_to_end(enterprise):
    settings, manifest = enterprise
    with run(settings) as (_, turn):
        clarified(turn, manifest)
        reply = turn("Compare the first two policies")
        assert len(reply.policy_ids) == 2 and all(assess_claims(reply, manifest))
