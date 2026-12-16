import os

import pytest
from pydantic import ValidationError

from insurance_poc.__main__ import main
from insurance_poc.config import Embedding, Settings
from insurance_poc.exceptions import ProviderError
from insurance_poc.providers.embeddings import create_embedding, unit_vectors
from insurance_poc.providers.llm import Capability, OfflineLLM, create_llm


def test_settings_precedence_and_secret_exclusion(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/application.yaml").write_text(
        "llm:\n  model: yaml-model\n  temperature: 1\nembedding:\n  batch_size: 9\nopenai_api_key: forbidden\n",
    )
    monkeypatch.delenv("LLM__MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert Settings().llm.model == "yaml-model"
    assert Settings().openai_api_key is None
    (tmp_path / ".env").write_text("LLM__MODEL=env-file-model\nOPENAI_API_KEY=sample-secret\n")
    assert Settings().llm.model == "env-file-model"
    monkeypatch.setenv("LLM__MODEL", "environment-model")
    cfg = Settings()
    assert cfg.llm.model == "environment-model" and cfg.llm.temperature == 1
    assert cfg.embedding.batch_size == 9 and cfg.retrieval.top_k == 5
    assert "sample-secret" not in cfg.model_dump_json()
    assert main(["validate-config"]) == 0


@pytest.mark.parametrize(
    "arg",
    [
        {"security": {"store_customer_pii": True}},
        {"security": {"allow_cloud_pii": True}},
        {"security": {"store_raw_messages": True}},
        {"security": {"pii_redaction": False}},
        {"observability": {"capture_raw_prompts": True}},
        {"frontend": {"host": "0.0.0.0"}},
        {"frontend": {"streaming_enabled": True}},
        {"vector_store": {"storage_mode": "disk"}},
        {"retrieval": {"metadata_filtering": False}},
        {"retrieval": {"fallback": {"preserve_hard_constraints": False}}},
        {"embedding": {"dimensions": -1}},
        {"llm": {"provider": "unknown"}},
        {"customer": {"minimum_age": 45, "maximum_age": 20}},
    ],
)
def test_unsafe_configuration_is_rejected(arg):
    with pytest.raises(ValidationError):
        Settings(**arg)


def test_required_model_and_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("INSURANCE_CONFIG_FILE", str(tmp_path / "missing.yaml"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LLM__MODEL"):
        Settings(llm={"provider": "ollama", "model": None}).check_llm()
    with pytest.raises(ValueError, match="API key"):
        Settings(llm={"provider": "openai", "model": "model"}, _env_file=None).check_llm()
    with pytest.raises(ProviderError):
        create_llm(Settings(llm={"model": None}))


@pytest.mark.parametrize("provider", ["ollama", "gemini", "openai"])
def test_real_adapter_construction_is_configuration_only(provider, monkeypatch, tmp_path):
    monkeypatch.setenv("INSURANCE_CONFIG_FILE", str(tmp_path / "missing.yaml"))
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder")
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder")
    result = create_llm(Settings(llm={"provider": provider, "model": "explicit"}), verify=False)
    assert result.provider == provider and result.model_name == "explicit"
    with pytest.raises(ProviderError, match="privacy"):
        result.text("fixture", {"email": "mira@example.test"})
    result.close()


def test_embedding_factory_and_matrix_validation(monkeypatch):
    import langchain_ollama

    class Fake:
        def __init__(self, **kwargs):
            assert kwargs["client_kwargs"]["timeout"] == 5

        def embed_documents(self, texts):
            return [[3, 4] for _ in texts]

        def embed_query(self, text):
            return [3, 4]

    monkeypatch.setattr(langchain_ollama, "OllamaEmbeddings", Fake)
    provider = create_embedding(
        Embedding(provider="ollama", model="embedding-model", timeout_seconds=5)
    )
    assert provider.embed_query("test") == [3, 4]
    assert provider.embed_documents(["one", "two"]) == [[3, 4], [3, 4]]
    provider.close()
    assert unit_vectors([[3, 4]], 2).tolist()[0] == pytest.approx([0.6, 0.8])
    for values in ([], [[float("nan")]], [[0, 0]], [[1], [1, 2]], ["invalid"]):
        with pytest.raises(ProviderError):
            unit_vectors(values)
    model = OfflineLLM()
    assert model.structured("test", {"deterministic": {"ready": True}}, Capability).ready
    assert model.text("test", {"deterministic": "fixture"}) == "fixture"
    model.close()


def test_local_embedding_respects_batching_and_expires_on_timeout(monkeypatch):
    import sys
    from threading import Event
    from types import SimpleNamespace

    import numpy as np

    wait = Event()

    class Encoder:
        def __init__(self, model, **kwargs):
            assert model == "cached-model"
            assert kwargs["local_files_only"] and not kwargs["trust_remote_code"]

        def encode(self, texts, **kwargs):
            assert kwargs["batch_size"] == 2
            if texts == ["slow"]:
                wait.wait(2)
            return np.asarray([[1.0, 0.0]] * len(texts))

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Encoder)
    )
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    embedding = create_embedding(Embedding(model="cached-model", batch_size=2, timeout_seconds=1))
    try:
        assert embedding.embed_documents(["one", "two"]) == [[1.0, 0.0], [1.0, 0.0]]
        embedding.timeout = 0.02
        with pytest.raises(ProviderError, match="timed out"):
            embedding.embed_query("slow")
        with pytest.raises(ProviderError, match="closed"):
            embedding.embed_query("test")
    finally:
        wait.set()
        embedding.close()


def test_chat_adapter_calls_structured_api_with_only_canonical_signals(monkeypatch, tmp_path):
    monkeypatch.setenv("INSURANCE_CONFIG_FILE", str(tmp_path / "missing.yaml"))
    import json
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    monkeypatch.setenv("OPENAI_API_KEY", "test-value")
    model = create_llm(Settings(llm={"provider": "openai", "model": "explicit"}), verify=False)
    model.close()
    calls = []

    def result(messages):
        calls.append(json.loads(messages[-1][1]))
        return {"parsed": Capability(ready=True), "raw": AIMessage(content="fixture")}

    model.client = SimpleNamespace(with_structured_output=lambda *_, **__: RunnableLambda(result))
    response = model.structured(
        "Readiness", {"signal": "insurance", "deterministic": "fixture"}, Capability
    )
    assert response.ready and calls == [{"task": "Readiness", "data": {"signal": "insurance"}}]
    model.close()


@pytest.mark.skipif(
    os.name != "nt", reason="The offline baseline was initially measured on Windows"
)
def test_host_executable_validate_config_rejects_unset_model(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM", raising=False)
    monkeypatch.delenv("LLM__MODEL", raising=False)
    assert main(["validate-config"]) == 1
    assert "LLM__MODEL" in capsys.readouterr().err
