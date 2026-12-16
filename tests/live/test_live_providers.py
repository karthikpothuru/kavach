"""Opt-in smoke tests. Never download models or call paid endpoints by default."""

import os

import pytest

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.config import Settings
from insurance_poc.evaluation import PROFILE
from insurance_poc.providers.embeddings import create_embedding, unit_vectors
from insurance_poc.providers.llm import Capability, create_llm

pytestmark = pytest.mark.live


def configured(variable):
    if os.getenv("INSURANCE_RUN_LIVE") != "1":
        pytest.skip("Set INSURANCE_RUN_LIVE=1 after authorizing the configured live models.")
    value = os.getenv(variable)
    if not value:
        pytest.skip(f"No explicitly configured model in {variable}.")
    return value


@pytest.mark.parametrize("provider", ["ollama", "gemini", "openai"])
def test_llm(provider):
    name = configured(f"INSURANCE_{provider.upper()}_LLM")
    if provider in {"gemini", "openai"} and os.getenv("INSURANCE_ALLOW_CLOUD") != "1":
        pytest.skip("Cloud model calls require INSURANCE_ALLOW_CLOUD=1.")
    model = create_llm(Settings(llm={"provider": provider, "model": name}))
    try:
        assert model.structured("Return the requested ready=true capability.", {}, Capability).ready
    finally:
        model.close()


@pytest.mark.parametrize("provider", ["huggingface", "ollama"])
def test_embeddings(provider):
    name = configured(f"INSURANCE_{provider.upper()}_EMBEDDING")
    config = Settings(embedding={"provider": provider, "model": name}).embedding
    model = create_embedding(config)
    try:
        query = unit_vectors([model.embed_query("policy wording")])
        assert (
            len(
                unit_vectors(
                    model.embed_documents(["insurance policy", "term policy"]), query.shape[1]
                )
            )
            == 2
        )
    finally:
        model.close()


def test_live_workflow(config):
    llm = configured("INSURANCE_LIVE_WORKFLOW_LLM")
    embedding = configured("INSURANCE_LIVE_WORKFLOW_EMBEDDING")
    if config.llm.provider in {"gemini", "openai"} and os.getenv("INSURANCE_ALLOW_CLOUD") != "1":
        pytest.skip("Cloud model calls require INSURANCE_ALLOW_CLOUD=1.")
    config.llm.model = llm
    config.embedding.model = embedding
    first = initialize_application(config)
    try:
        sid = first.create_session()
        first.process_message(Message(session_id=sid, text=PROFILE))
        reply = first.process_message(
            Message(
                session_id=sid,
                text="Find a 40-year pure term policy with minimum 1 crore coverage",
            )
        )
        assert set(reply.policy_ids) == {"SSI-PURE-102", "VCA-PURE-110"}
        assert "[SSI-PURE-102 | UIN: SSI674N35V01]" in reply.text
        assert first.end_session(sid)
    finally:
        first.close_application()
    second = initialize_application(config)
    try:
        sid = second.create_session()
        second.process_message(Message(session_id=sid, text=PROFILE))
        assert "term 40" in second.process_message(Message(session_id=sid, text="resume")).text
        second.process_message(Message(session_id=sid, text="confirm resume"))
        no_match = second.process_message(
            Message(
                session_id=sid,
                text="Find an exact 20-year pure term policy with minimum 1 crore coverage",
            )
        )
        assert no_match.policy_ids == ()
        assert "No matching policies" in no_match.text
    finally:
        second.close_application()
